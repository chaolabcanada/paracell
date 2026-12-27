"""Perceptual, structural, and edge-preserving losses & metrics for Virtual Cell Painting.

Combines pixel-level L1 error with a 3-scale multi-scale structural similarity (MS-SSIM)
objective (Wang, Simoncelli, & Bovik, 2003) and Sobel edge-gradient fidelity, and evaluates
per-stain SSIM and Pearson correlation following standard label-free virtual Cell Painting
benchmarks (Cross-Zamirski et al., 2022).

References
----------

* Wang, Z., Simoncelli, E. P., & Bovik, A. C. (2003). Multiscale structural similarity for
  image quality assessment. *Proc. 37th Asilomar Conference on Signals, Systems and
  Computers*, 2, 1398-1402. https://doi.org/10.1109/ACSSC.2003.1292216
* Cross-Zamirski, J. O., Mouchet, E., Williams, G., Schönlieb, C.-B., Turkki, R., &
  Wang, Y. (2022). Label-free prediction of cell painting from brightfield images.
  *Scientific Reports*, 12, 10001. https://doi.org/10.1038/s41598-022-12914-x
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class VirtualCPLoss(nn.Module):
    """Combined ``L1 + ms_ssim_weight * MS-SSIM(3-scale) + sobel_weight * Sobel`` loss."""

    def __init__(
        self,
        channels: int = 5,
        win_size: int = 11,
        ms_ssim_weight: float = 0.5,
        sobel_weight: float = 0.15,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.ms_ssim_weight = float(ms_ssim_weight)
        self.sobel_weight = float(sobel_weight)

        coords = torch.arange(win_size, dtype=torch.float32) - win_size // 2
        g = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
        g = g / g.sum()
        w2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0).repeat(self.channels, 1, 1, 1)
        self.register_buffer("ssim_win", w2d)

        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        ky = kx.t()
        self.register_buffer("sobel_x", kx.view(1, 1, 3, 3).repeat(self.channels, 1, 1, 1))
        self.register_buffer("sobel_y", ky.view(1, 1, 3, 3).repeat(self.channels, 1, 1, 1))

    def _ssim_per_channel(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pad = self.ssim_win.shape[-1] // 2
        mu_x = F.conv2d(x, self.ssim_win, padding=pad, groups=self.channels)
        mu_y = F.conv2d(y, self.ssim_win, padding=pad, groups=self.channels)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sig_x2 = F.conv2d(x * x, self.ssim_win, padding=pad, groups=self.channels) - mu_x2
        sig_y2 = F.conv2d(y * y, self.ssim_win, padding=pad, groups=self.channels) - mu_y2
        sig_xy = F.conv2d(x * y, self.ssim_win, padding=pad, groups=self.channels) - mu_xy
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2.clamp(min=0.0) + sig_y2.clamp(min=0.0) + c2)
        return (num / den.clamp(min=1e-8)).mean(dim=(-2, -1))

    def ms_ssim_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        s1 = self._ssim_per_channel(pred, target).mean()
        p2, t2 = F.avg_pool2d(pred, 2), F.avg_pool2d(target, 2)
        s2 = self._ssim_per_channel(p2, t2).mean()
        p3, t3 = F.avg_pool2d(p2, 2), F.avg_pool2d(t2, 2)
        s3 = self._ssim_per_channel(p3, t3).mean()
        return 1.0 - (0.5 * s1 + 0.3 * s2 + 0.2 * s3)

    def sobel_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        gx_p = F.conv2d(pred, self.sobel_x, padding=1, groups=self.channels)
        gy_p = F.conv2d(pred, self.sobel_y, padding=1, groups=self.channels)
        gx_t = F.conv2d(target, self.sobel_x, padding=1, groups=self.channels)
        gy_t = F.conv2d(target, self.sobel_y, padding=1, groups=self.channels)
        return 0.5 * (F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        return (
            F.l1_loss(p, t)
            + self.ms_ssim_weight * self.ms_ssim_loss(p, t)
            + self.sobel_weight * self.sobel_loss(p, t)
        )


@torch.inference_mode()
def compute_batch_ssim_pearson(
    pred: torch.Tensor,
    target: torch.Tensor,
    loss_fn: Optional[VirtualCPLoss] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-sample, per-channel ``(B, C)`` SSIM and Pearson correlation arrays."""
    p = pred.float()
    t = target.float()
    if loss_fn is None:
        loss_fn = VirtualCPLoss(channels=int(p.shape[1])).to(p.device)
    ssim_bc = loss_fn._ssim_per_channel(p, t).cpu().numpy()
    pf = p.flatten(2)
    tf = t.flatten(2)
    pm = pf - pf.mean(dim=-1, keepdim=True)
    tm = tf - tf.mean(dim=-1, keepdim=True)
    num = (pm * tm).sum(dim=-1)
    den = torch.sqrt(
        (pm * pm).sum(dim=-1).clamp(min=1e-12) * (tm * tm).sum(dim=-1).clamp(min=1e-12)
    )
    pear_bc = (num / den).clamp(-1.0, 1.0).cpu().numpy()
    return ssim_bc, pear_bc


__all__ = ["VirtualCPLoss", "compute_batch_ssim_pearson"]
