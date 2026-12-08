"""AnySensorVO: learned frame-to-frame odometry that runs on any subset of sensors.

Lineage
  * PointNav-VO (Zhao et al., ICCV 2021, Apache-2.0): a CNN regresses the planar
    motion (dx, dz, dyaw) between two RGB-D frames; separate models per discrete
    action, or an action embedding; left/right mirror ("geometric invariance") loss.
  * VOT (Memmel, Bachmann, Zamir, 2023): train with whole sensors randomly dropped
    so one model survives a missing modality at test time.

What is different here
  * No discrete actions. A real vehicle moves continuously, so the conditioning
    input is a *motion prior* from the IMU and wheels over the same interval
    (gyro-integrated yaw, wheel distance), each with a "present" flag.
  * Modalities: RGB, depth and thermal, each with its own stem, fused by a masked
    mean so any non-empty subset works.
  * The head predicts a mean AND a log-variance per axis, so the fusion filter gets
    a per-frame covariance instead of a constant guess (heteroscedastic regression).

Frames are planar REP-103: dx forward, dy left, dyaw counter-clockwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

MODALITIES = ("rgb", "depth", "thermal")
CHANNELS = {"rgb": 3, "depth": 1, "thermal": 1}


@dataclass
class VOConfig:
    height: int = 48
    width: int = 64
    width_mult: int = 32  # base channel count
    prior_dim: int = 4  # [gyro_dyaw, wheel_dist, gyro_present, wheel_present]
    modality_dropout: float = 0.3  # training only: probability to drop each modality
    logvar_min: float = -12.0
    logvar_max: float = 4.0


def _block(cin: int, cout: int, stride: int) -> nn.Sequential:
    # BatchNorm, not GroupNorm: per-sample normalisation would subtract the uniform depth
    # change that forward motion causes, which is exactly the signal for dx.
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class AnySensorVO(nn.Module):
    def __init__(self, cfg: VOConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or VOConfig()
        w = cfg.width_mult
        # one stem per modality; each sees the frame pair stacked on channels
        # stem input: prev, cur and their difference (the difference makes small motions easy to see)
        self.stems = nn.ModuleDict({m: _block(3 * CHANNELS[m], w, 2) for m in MODALITIES})
        self.trunk = nn.Sequential(_block(w, 2 * w, 2), _block(2 * w, 4 * w, 2), _block(4 * w, 4 * w, 2))
        # keep the spatial layout (where things moved matters), as PointNav-VO's flatten does
        self.pool = nn.AdaptiveAvgPool2d((3, 4))
        self.compress = nn.Sequential(nn.Conv2d(4 * w, 32, 1), nn.ReLU(inplace=True))
        self.prior = nn.Sequential(nn.Linear(cfg.prior_dim, 64), nn.ReLU(inplace=True))
        self.head = nn.Sequential(
            nn.Linear(32 * 12 + 64 + len(MODALITIES), 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 6),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """batch: '<m>_prev', '<m>_cur' (B,C,H,W) for present modalities, 'prior' (B,4),
        optional 'mask' (B,3) of present modalities. Returns (mean (B,3), logvar (B,3))."""
        any_key = next(k for k in batch if k.endswith("_prev"))
        B = batch[any_key].shape[0]
        dev = batch[any_key].device
        mask = batch.get("mask")
        if mask is None:
            mask = torch.stack(
                [torch.full((B,), float(f"{m}_prev" in batch), device=dev) for m in MODALITIES], dim=1
            )
        mask = mask.float()
        if self.training and self.cfg.modality_dropout > 0:
            drop = (torch.rand_like(mask) < self.cfg.modality_dropout).float()
            keep = mask * (1 - drop)
            # never drop everything: fall back to the original mask where all were dropped
            empty = keep.sum(1, keepdim=True) == 0
            mask = torch.where(empty, mask, keep)

        feats, weights = [], []
        for i, m in enumerate(MODALITIES):
            if f"{m}_prev" not in batch:
                continue
            a, b = batch[f"{m}_prev"], batch[f"{m}_cur"]
            x = torch.cat([a, b, (b - a) * 4.0], dim=1)
            f = self.stems[m](x)
            wgt = mask[:, i].view(B, 1, 1, 1)
            feats.append(f * wgt)
            weights.append(wgt)
        fused = torch.stack(feats).sum(0) / torch.stack(weights).sum(0).clamp_min(1e-6)
        z = self.compress(self.pool(self.trunk(fused))).flatten(1)
        p = self.prior(batch["prior"].float())
        out = self.head(torch.cat([z, p, mask], dim=1))
        mean, logvar = out[:, :3], out[:, 3:].clamp(self.cfg.logvar_min, self.cfg.logvar_max)
        return mean, logvar


def mirror_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Left-right mirror of a batch: images flipped, prior yaw negated."""
    out = {}
    for k, v in batch.items():
        if k.endswith("_prev") or k.endswith("_cur"):
            out[k] = torch.flip(v, dims=[3])
        elif k == "prior":
            v = v.clone()
            v[:, 0] = -v[:, 0]
            out[k] = v
        else:
            out[k] = v
    return out


MIRROR_SIGN = torch.tensor([1.0, -1.0, -1.0])  # (dx, dy, dyaw) under a left-right mirror
