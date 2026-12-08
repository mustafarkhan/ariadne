"""Losses for AnySensorVO."""

from __future__ import annotations

import torch

from .model import MIRROR_SIGN


def gaussian_nll(mean: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-axis Gaussian negative log-likelihood (constant dropped), averaged."""
    return (0.5 * (logvar + (target - mean) ** 2 * torch.exp(-logvar))).mean()


def mirror_consistency(mean: torch.Tensor, mean_mirrored: torch.Tensor) -> torch.Tensor:
    """PointNav-VO's geometric invariance: the mirrored input must give the mirrored motion."""
    return ((mean - mean_mirrored * MIRROR_SIGN.to(mean.device)) ** 2).mean()
