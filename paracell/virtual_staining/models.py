"""Virtual Cell Painting neural architectures (brightfield -> multi-channel fluorescence).

Self-contained multi-scale U-Net built solely on ``torch`` and ``timm`` (already part of
``paracell[v3]``) with zero additional dependencies and strict BSD-3-Clause compatibility.
Inspired by label-free brightfield-to-fluorescence and virtual Cell Painting translation
frameworks (Christiansen et al., 2018; Ounkomol et al., 2018; Cross-Zamirski et al., 2022).

References
----------

* Cross-Zamirski, J. O., Mouchet, E., Williams, G., Schönlieb, C.-B., Turkki, R., &
  Wang, Y. (2022). Label-free prediction of cell painting from brightfield images.
  *Scientific Reports*, 12, 10001. https://doi.org/10.1038/s41598-022-12914-x
* Christiansen, E. M., Yang, S. J., Ando, D. M., et al. (2018). In silico labeling:
  predicting fluorescent labels in unlabeled images. *Cell*, 173(3), 792-803.e19.
  https://doi.org/10.1016/j.cell.2018.03.040
* Ounkomol, C., Seshamani, S., Maleckar, M. M., Collman, F., & Johnson, G. R. (2018).
  Label-free prediction of three-dimensional fluorescence images from transmitted-light
  microscopy. *Nature Methods*, 15(11), 917-920. https://doi.org/10.1038/s41592-018-0111-2
* Bray, M.-A., Singh, S., Han, H., et al. (2016). Cell Painting, a high-content
  image-based assay for morphological profiling using multiplexed fluorescent dyes.
  *Nature Protocols*, 11(9), 1757-1774. https://doi.org/10.1038/nprot.2016.105
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_VIRTUAL_CP_CHANNELS: Tuple[str, ...] = ("Mito", "AGP", "RNA", "ER", "DNA")
DEFAULT_BF_INPUT_CHANNELS: Tuple[str, str, str] = ("HighZBF", "Brightfield", "LowZBF")


class _UpBlock(nn.Module):
    """Residual bilinear upsampling decoder block with GroupNorm and SiLU."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        c_mid = in_ch + skip_ch
        groups = 8 if out_ch % 8 == 0 else (4 if out_ch % 4 == 0 else 1)
        self.conv1 = nn.Conv2d(c_mid, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, out_ch)
        self.skip_proj = (
            nn.Conv2d(c_mid, out_ch, kernel_size=1, bias=False)
            if c_mid != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        cat = torch.cat([x, skip], dim=1)
        h = F.silu(self.gn1(self.conv1(cat)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip_proj(cat))


class VirtualCPUNet(nn.Module):
    """Multi-scale ResNet34-UNet with full-resolution edge skip for Virtual Cell Painting.

    Maps label-free brightfield inputs (default 5 channels: ``[LowZBF, Brightfield, HighZBF,
    DPC_phase, DPC_curv]``, or 3-channel brightfield RGB) to predicted fluorescence stains
    (default 5 channels: ``[Mito, AGP, RNA, ER, DNA]``) in ``[0, 1]``.

    Args:
        encoder_name: Any ``timm`` feature-pyramid backbone (default ``"resnet34"``).
        in_chans: Number of brightfield / phase input channels (default ``5``).
        out_chans: Number of synthesized fluorescence channels (default ``5``).
        pretrained_encoder: Whether to load ImageNet encoder weights (set ``True`` for
            training from scratch; ``False`` when loading a trained Virtual CP checkpoint).
    """

    def __init__(
        self,
        encoder_name: str = "resnet34",
        in_chans: int = 5,
        out_chans: int = 5,
        pretrained_encoder: bool = False,
    ) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "timm>=1.0 is required for VirtualCPUNet (install via `pip install 'paracell[v3]'`)."
            ) from exc

        self.encoder_name = str(encoder_name)
        self.in_chans = int(in_chans)
        self.out_chans = int(out_chans)

        self.encoder = timm.create_model(
            self.encoder_name,
            pretrained=bool(pretrained_encoder),
            in_chans=self.in_chans,
            features_only=True,
        )
        chs = self.encoder.feature_info.channels()
        if len(chs) < 5:
            raise ValueError(
                f"Encoder {self.encoder_name!r} exposes only {len(chs)} feature stages; "
                "VirtualCPUNet requires a 5-stage pyramid (e.g. 'resnet34')."
            )

        # Full-resolution (1x) skip stem preserves crisp sub-micron edges and puncta
        self.fullres_stem = nn.Sequential(
            nn.Conv2d(self.in_chans, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
        )
        self.up4 = _UpBlock(chs[-1], chs[-2], 256)
        self.up3 = _UpBlock(256, chs[-3], 128)
        self.up2 = _UpBlock(128, chs[-4], 64)
        self.up1 = _UpBlock(64, chs[-5], 64)
        self.up0 = _UpBlock(64, 32, 32)
        self.head = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, self.out_chans, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.fullres_stem(x)
        feats = self.encoder(x)
        f1, f2, f3, f4, f5 = feats[-5], feats[-4], feats[-3], feats[-2], feats[-1]
        d = self.up4(f5, f4)
        d = self.up3(d, f3)
        d = self.up2(d, f2)
        d = self.up1(d, f1)
        d = self.up0(d, s0)
        return torch.sigmoid(self.head(d))


__all__ = [
    "DEFAULT_VIRTUAL_CP_CHANNELS",
    "DEFAULT_BF_INPUT_CHANNELS",
    "VirtualCPUNet",
]
