"""Segmentation-free Field-of-View (FOV) foundation-model embedding extractors.

Provides a native FOV-level embedding mode alongside Paracell's default single-cell
mode (``EMBEDDING_MODES = ("single_cell", "fov", "both")``):

* ``single_cell`` (default): Cellpose-SAM v4 single-cell segmentation + 6 classical
  structural modules + masked single-cell ``DINOv3-ViT-L`` and ``OpenPhenom`` embeddings.
  Required whenever single-cell gating (e.g., transient GFP+ transfection), causal
  single-cell dosage decoupling, ``Gated ABMIL``, or background-free subcellular grounding
  is needed.
* ``fov``: Segmentation-free whole-FOV (or ``tile_grid x tile_grid`` multiscale tiled)
  foundation embeddings via ``DINOv3-ViT-L`` and ``OpenPhenom``. Runs 50-200x faster than
  per-cell extraction (1-5 forward passes per FOV instead of ~200 cells) and captures
  colony confluence, cell density, and multicellular neighborhood context on homogeneous
  perturbation screens.
* ``both``: Joint multiscale profiling sharing the exact same GPU ``_ModelCache`` weights
  with zero duplicate VRAM overhead.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch

from paracell.feature_extraction.backbones import (
    CHANNEL_MODES,
    DINOv2RegViTLFeatureExtractor,
    DINOv3ViTHFeatureExtractor,
    DINOv3ViTLFeatureExtractor,
    OpenPhenomFeatureExtractor,
    TimmViTFeatureExtractor,
    _ensure_float32_channels,
)
from paracell.paradata import FOV

EMBEDDING_MODES = ("single_cell", "fov", "both")


def _extract_multiscale_views_2d(
    img: np.ndarray,
    size: int,
    tile_grid: int = 2,
    include_global: bool = True,
) -> np.ndarray:
    """Build ``(V, size, size)`` float32 views of a 2D FOV image.

    * ``tile_grid=1``: single globally resized FOV view ``(1, size, size)``.
    * ``tile_grid>=2``: ``tile_grid * tile_grid`` non-overlapping spatial tiles resized to
      ``(size, size)`` (plus optional global FOV view when ``include_global=True``).
    """
    h, w = img.shape
    views: List[np.ndarray] = []
    if tile_grid <= 1 or include_global:
        views.append(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))
    if tile_grid > 1:
        ys = np.linspace(0, h, tile_grid + 1, dtype=int)
        xs = np.linspace(0, w, tile_grid + 1, dtype=int)
        for r in range(tile_grid):
            for c in range(tile_grid):
                tile = img[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
                views.append(cv2.resize(tile, (size, size), interpolation=cv2.INTER_AREA))
    return np.stack(views, axis=0).astype(np.float32, copy=False)


class FOVTimmViTFeatureExtractor:
    """Segmentation-free FOV-level embedding extractor reusing ``TimmViTFeatureExtractor`` weights."""

    name = "FOV-TimmViT"
    prefix = "FOV_TIMMVIT"

    def __init__(
        self,
        backbone: Optional[TimmViTFeatureExtractor] = None,
        tile_grid: int = 2,
        include_global: bool = True,
        prefix: Optional[str] = None,
        channel_mode: Optional[str] = None,
        rgb_channels: Optional[Sequence[str]] = None,
        rgb_label: Optional[str] = None,
        channel_subset: Optional[Sequence[str]] = None,
    ):
        self.backbone = backbone if backbone is not None else DINOv3ViTLFeatureExtractor()
        self.tile_grid = max(1, int(tile_grid))
        self.include_global = bool(include_global)
        if prefix is not None:
            self.prefix = prefix
        elif hasattr(self.backbone, "prefix"):
            self.prefix = f"FOV_{self.backbone.prefix}"

        resolved_mode = (
            channel_mode
            if channel_mode is not None
            else getattr(self.backbone, "channel_mode", "bag_of_channels")
        )
        if resolved_mode not in CHANNEL_MODES:
            raise ValueError(f"channel_mode must be one of {CHANNEL_MODES}, got {resolved_mode!r}")
        self.channel_mode = resolved_mode
        self.rgb_channels = (
            tuple(rgb_channels)
            if rgb_channels is not None
            else getattr(self.backbone, "rgb_channels", None)
        )
        if self.rgb_channels is not None and len(self.rgb_channels) != 3:
            raise ValueError(
                f"rgb_channels must have exactly 3 channel names; got {len(self.rgb_channels)}"
            )
        self.rgb_label = (
            str(rgb_label) if rgb_label is not None else getattr(self.backbone, "rgb_label", "RGB")
        )
        self.channel_subset = (
            tuple(channel_subset)
            if channel_subset is not None
            else getattr(self.backbone, "channel_subset", None)
        )

    def _resolve_active_channels(self, fov: FOV) -> List[str]:
        if self.channel_mode == "rgb_triplet":
            if self.rgb_channels is not None:
                missing = [c for c in self.rgb_channels if c not in fov.channels]
                if missing:
                    raise KeyError(
                        f"rgb_channels {missing} not found in FOV {fov.prefix!r} "
                        f"(available: {list(fov.channels)})"
                    )
                return list(self.rgb_channels)
            if len(fov.channels) == 3:
                return list(fov.channels.keys())
            bf_default = ("LowZBF", "Brightfield", "HighZBF")
            if all(c in fov.channels for c in bf_default):
                return list(bf_default)
            raise ValueError(
                f"channel_mode='rgb_triplet' requires 3 channels or explicit rgb_channels; "
                f"FOV {fov.prefix!r} has {list(fov.channels)}"
            )
        if self.channel_subset is not None:
            return [c for c in self.channel_subset if c in fov.channels]
        return list(fov.channels.keys())

    def extract_fov_embedding(self, fov: FOV) -> Dict[str, float]:
        """Return a flat dict of ``{prefix}__{chan}_Feature_{i}`` for one FOV (no masks needed)."""
        chan_names = self._resolve_active_channels(fov)
        if not chan_names:
            return {}
        _ensure_float32_channels(fov)
        size = self.backbone.img_size
        per_ch_views = []
        n_views = 0
        for ch in chan_names:
            arr = fov.get_processed_channel(plabel="float32", channel=ch)
            v = _extract_multiscale_views_2d(
                arr, size=size, tile_grid=self.tile_grid, include_global=self.include_global
            )
            n_views = v.shape[0]
            per_ch_views.append(v)

        if self.channel_mode == "rgb_triplet":
            # Stack 3 planes into joint RGB views: (V, 3, S, S)
            batch_np = np.stack(per_ch_views, axis=1).astype(np.float32, copy=False)
            embs = self.backbone._run_batched_tensor(torch.from_numpy(batch_np))
            vec = embs.mean(axis=0)
            return {
                f"{self.prefix}__{self.rgb_label}_Feature_{i + 1}": float(val)
                for i, val in enumerate(vec)
            }

        # Shape: (n_chans * n_views, 1, S, S)
        batch_np = np.concatenate(per_ch_views, axis=0)[:, None, :, :]
        embs = self.backbone._run_batched_tensor(torch.from_numpy(batch_np))
        embed_dim = embs.shape[1]
        # Average across multiscale views per channel -> (n_chans, D)
        embs_ch = embs.reshape(len(chan_names), n_views, embed_dim).mean(axis=1)
        out: Dict[str, float] = {}
        for ch, vec in zip(chan_names, embs_ch):
            for i, val in enumerate(vec):
                out[f"{self.prefix}__{ch}_Feature_{i + 1}"] = float(val)
        return out

    def extract_fov_batch(self, fovs: Sequence[FOV]) -> List[Dict[str, float]]:
        """Batch-extract FOV embeddings across multiple FOVs in a single GPU pass."""
        if not fovs:
            return []
        size = self.backbone.img_size
        per_fov_meta: List[Tuple[List[str], int]] = []
        chunks: List[np.ndarray] = []

        for fov in fovs:
            chan_names = self._resolve_active_channels(fov)
            if not chan_names:
                per_fov_meta.append(([], 0))
                continue
            _ensure_float32_channels(fov)
            per_ch_views = []
            n_views = 0
            for ch in chan_names:
                arr = fov.get_processed_channel(plabel="float32", channel=ch)
                v = _extract_multiscale_views_2d(
                    arr, size=size, tile_grid=self.tile_grid, include_global=self.include_global
                )
                n_views = v.shape[0]
                per_ch_views.append(v)
            if self.channel_mode == "rgb_triplet":
                chunks.append(np.stack(per_ch_views, axis=1).astype(np.float32, copy=False))
            else:
                chunks.append(np.concatenate(per_ch_views, axis=0)[:, None, :, :])
            per_fov_meta.append((chan_names, n_views))

        if not chunks:
            return [{} for _ in fovs]

        batch_np = np.concatenate(chunks, axis=0)
        embs = self.backbone._run_batched_tensor(torch.from_numpy(batch_np))
        embed_dim = embs.shape[1]

        results: List[Dict[str, float]] = []
        cursor = 0
        for chan_names, n_views in per_fov_meta:
            if not chan_names:
                results.append({})
                continue
            if self.channel_mode == "rgb_triplet":
                vec = embs[cursor : cursor + n_views].mean(axis=0)
                cursor += n_views
                results.append(
                    {
                        f"{self.prefix}__{self.rgb_label}_Feature_{i + 1}": float(val)
                        for i, val in enumerate(vec)
                    }
                )
            else:
                span = len(chan_names) * n_views
                embs_ch = (
                    embs[cursor : cursor + span]
                    .reshape(len(chan_names), n_views, embed_dim)
                    .mean(axis=1)
                )
                cursor += span
                rec: Dict[str, float] = {}
                for ch, vec in zip(chan_names, embs_ch):
                    for i, val in enumerate(vec):
                        rec[f"{self.prefix}__{ch}_Feature_{i + 1}"] = float(val)
                results.append(rec)
        return results


class FOVDINOv3ViTLFeatureExtractor(FOVTimmViTFeatureExtractor):
    """Segmentation-free FOV-level ``DINOv3-ViT-L`` extractor sharing ``_ModelCache`` weights."""

    name = "FOV-DINOv3-ViT-L"
    prefix = "FOV_DINOV3_VITL"

    def __init__(
        self,
        img_size: int = 224,
        batch_size: int = 256,
        tile_grid: int = 2,
        include_global: bool = True,
        pool_mode: str = "cls",
        channel_mode: str = "bag_of_channels",
        rgb_channels: Optional[Sequence[str]] = None,
        rgb_label: str = "RGB",
        channel_subset: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            backbone=DINOv3ViTLFeatureExtractor(
                img_size=img_size,
                batch_size=batch_size,
                pool_mode=pool_mode,
                channel_mode=channel_mode,
                rgb_channels=rgb_channels,
                rgb_label=rgb_label,
                channel_subset=channel_subset,
            ),
            tile_grid=tile_grid,
            include_global=include_global,
            prefix=self.prefix,
        )


class FOVDINOv3ViTHFeatureExtractor(FOVTimmViTFeatureExtractor):
    """Segmentation-free FOV-level ``DINOv3-ViT-H+`` extractor sharing ``_ModelCache`` weights."""

    name = "FOV-DINOv3-ViT-H"
    prefix = "FOV_DINOV3_VITH"

    def __init__(
        self,
        img_size: int = 224,
        batch_size: int = 64,
        tile_grid: int = 2,
        include_global: bool = True,
        pool_mode: str = "cls",
        channel_mode: str = "bag_of_channels",
        rgb_channels: Optional[Sequence[str]] = None,
        rgb_label: str = "RGB",
        channel_subset: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            backbone=DINOv3ViTHFeatureExtractor(
                img_size=img_size,
                batch_size=batch_size,
                pool_mode=pool_mode,
                channel_mode=channel_mode,
                rgb_channels=rgb_channels,
                rgb_label=rgb_label,
                channel_subset=channel_subset,
            ),
            tile_grid=tile_grid,
            include_global=include_global,
            prefix=self.prefix,
        )


class FOVDINOv2RegViTLFeatureExtractor(FOVTimmViTFeatureExtractor):
    """Segmentation-free FOV-level ``DINOv2-Reg4-ViT-L`` extractor sharing ``_ModelCache`` weights."""

    name = "FOV-DINOv2-Reg4-ViT-L"
    prefix = "FOV_DINOV2_REG_VITL"

    def __init__(
        self,
        img_size: int = 224,
        batch_size: int = 256,
        tile_grid: int = 2,
        include_global: bool = True,
        pool_mode: str = "cls",
        channel_mode: str = "bag_of_channels",
        rgb_channels: Optional[Sequence[str]] = None,
        rgb_label: str = "RGB",
        channel_subset: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            backbone=DINOv2RegViTLFeatureExtractor(
                img_size=img_size,
                batch_size=batch_size,
                pool_mode=pool_mode,
                channel_mode=channel_mode,
                rgb_channels=rgb_channels,
                rgb_label=rgb_label,
                channel_subset=channel_subset,
            ),
            tile_grid=tile_grid,
            include_global=include_global,
            prefix=self.prefix,
        )


class FOVOpenPhenomFeatureExtractor:
    """Segmentation-free multi-channel FOV-level ``OpenPhenom`` (CA-MAE) extractor.

    Matches OpenPhenom's native pretraining regime (joint multi-channel ``(C, 256, 256)``
    crops scaled by FOV 99.9th percentile) while reusing the same ``_ModelCache`` weights
    as single-cell ``OpenPhenomFeatureExtractor``.

    When ``backbone.return_channelwise_embeddings=True``, emits per-channel embeddings
    ``{prefix}__{chan}_Feature_{i}`` (matching single-cell OpenPhenom column names) so
    individual stains (e.g. Virtual AGP) can be profiled directly.
    """

    name = "FOV-OpenPhenom"
    prefix = "FOV_OPENPHENOM"

    def __init__(
        self,
        backbone: Optional[OpenPhenomFeatureExtractor] = None,
        tile_grid: int = 2,
        include_global: bool = True,
        channel_subset: Optional[Sequence[str]] = None,
    ):
        self.backbone = backbone if backbone is not None else OpenPhenomFeatureExtractor()
        self.tile_grid = max(1, int(tile_grid))
        self.include_global = bool(include_global)
        self.channel_subset = (
            tuple(channel_subset)
            if channel_subset is not None
            else getattr(self.backbone, "channel_subset", None)
        )

    def _resolve_active_channels(self, fov: FOV) -> List[str]:
        if self.channel_subset is not None:
            return [c for c in self.channel_subset if c in fov.channels]
        return list(fov.channels.keys())

    def extract_fov_embedding(self, fov: FOV) -> Dict[str, float]:
        chan_names = self._resolve_active_channels(fov)
        if not chan_names:
            return {}
        _ensure_float32_channels(fov)
        f32_chans = [fov.get_processed_channel(plabel="float32", channel=c) for c in chan_names]
        scales = self.backbone._fov_scales(f32_chans)
        size = self.backbone.img_size

        per_ch = []
        for arr, hi in zip(f32_chans, scales):
            v = _extract_multiscale_views_2d(
                arr, size=size, tile_grid=self.tile_grid, include_global=self.include_global
            )
            scaled = np.stack(
                [self.backbone._to_input(v[i], hi) for i in range(v.shape[0])], axis=0
            )
            per_ch.append(scaled)
        # (V, C, 256, 256)
        stacks = np.stack(per_ch, axis=1)
        if self.backbone.input_dtype == "uint8":
            tensor = torch.from_numpy(np.rint(stacks).astype(np.uint8))
        else:
            tensor = torch.from_numpy(stacks.astype(np.float32, copy=False))
        embs = self.backbone._run_batched_tensor(tensor)  # (V, D) or (V, C*D)
        vec = embs.mean(axis=0)
        if self.backbone.return_channelwise_embeddings:
            if vec.shape[0] % len(chan_names) != 0:
                raise ValueError(
                    f"Channelwise embedding width {vec.shape[0]} not divisible by {len(chan_names)} channels"
                )
            per_chan = vec.shape[0] // len(chan_names)
            mat = vec.reshape(len(chan_names), per_chan)
            out: Dict[str, float] = {}
            for ch, ch_vec in zip(chan_names, mat):
                for i, val in enumerate(ch_vec):
                    out[f"{self.prefix}__{ch}_Feature_{i + 1}"] = float(val)
            return out
        return {f"{self.prefix}__Feature_{i + 1}": float(val) for i, val in enumerate(vec)}

    def extract_fov_batch(self, fovs: Sequence[FOV]) -> List[Dict[str, float]]:
        """Batch-extract FOV OpenPhenom embeddings across multiple FOVs sharing identical channel count."""
        if not fovs:
            return []
        size = self.backbone.img_size
        per_fov_meta: List[Tuple[List[str], int]] = []
        chunks: List[np.ndarray] = []
        expected_c: Optional[int] = None

        for fov in fovs:
            chan_names = self._resolve_active_channels(fov)
            if not chan_names:
                per_fov_meta.append(([], 0))
                continue
            if expected_c is None:
                expected_c = len(chan_names)
            elif len(chan_names) != expected_c:
                # Heterogeneous channel counts across FOVs -> safe per-FOV fallback
                return [self.extract_fov_embedding(f) for f in fovs]

            _ensure_float32_channels(fov)
            f32_chans = [fov.get_processed_channel(plabel="float32", channel=c) for c in chan_names]
            scales = self.backbone._fov_scales(f32_chans)
            per_ch = []
            n_views = 0
            for arr, hi in zip(f32_chans, scales):
                v = _extract_multiscale_views_2d(
                    arr, size=size, tile_grid=self.tile_grid, include_global=self.include_global
                )
                n_views = v.shape[0]
                scaled = np.stack(
                    [self.backbone._to_input(v[i], hi) for i in range(n_views)], axis=0
                )
                per_ch.append(scaled)
            chunks.append(np.stack(per_ch, axis=1))
            per_fov_meta.append((chan_names, n_views))

        if not chunks:
            return [{} for _ in fovs]

        stacks = np.concatenate(chunks, axis=0)
        if self.backbone.input_dtype == "uint8":
            tensor = torch.from_numpy(np.rint(stacks).astype(np.uint8))
        else:
            tensor = torch.from_numpy(stacks.astype(np.float32, copy=False))
        embs = self.backbone._run_batched_tensor(tensor)

        results: List[Dict[str, float]] = []
        cursor = 0
        for chan_names, n_views in per_fov_meta:
            if not chan_names:
                results.append({})
                continue
            vec = embs[cursor : cursor + n_views].mean(axis=0)
            cursor += n_views
            if self.backbone.return_channelwise_embeddings:
                per_chan = vec.shape[0] // len(chan_names)
                mat = vec.reshape(len(chan_names), per_chan)
                rec: Dict[str, float] = {}
                for ch, ch_vec in zip(chan_names, mat):
                    for i, val in enumerate(ch_vec):
                        rec[f"{self.prefix}__{ch}_Feature_{i + 1}"] = float(val)
                results.append(rec)
            else:
                results.append(
                    {f"{self.prefix}__Feature_{i + 1}": float(val) for i, val in enumerate(vec)}
                )
        return results


def build_fov_extractors(
    analyses: Optional[Sequence[object]] = None,
    tile_grid: int = 2,
    include_global: bool = True,
    channel_mode: Optional[str] = None,
    rgb_channels: Optional[Sequence[str]] = None,
    rgb_label: Optional[str] = None,
    channel_subset: Optional[Sequence[str]] = None,
) -> List[object]:
    """Construct FOV-level extractors sharing GPU backbone instances with ``analyses``.

    If ``analyses`` contains ``TimmViTFeatureExtractor`` (e.g. ``DINOv3ViTLFeatureExtractor``)
    or ``OpenPhenomFeatureExtractor`` instances, they are wrapped directly so ``_ModelCache``
    GPU weights are shared with zero duplicate VRAM. If none are present, defaults to
    ``[FOVDINOv3ViTLFeatureExtractor, FOVOpenPhenomFeatureExtractor]``.
    """
    out: List[object] = []
    seen_prefixes: set = set()
    for ext in analyses or ():
        if isinstance(ext, (FOVTimmViTFeatureExtractor, FOVOpenPhenomFeatureExtractor)):
            if ext.prefix not in seen_prefixes:
                seen_prefixes.add(ext.prefix)
                out.append(ext)
        elif isinstance(ext, TimmViTFeatureExtractor):
            wrapped = FOVTimmViTFeatureExtractor(
                backbone=ext,
                tile_grid=tile_grid,
                include_global=include_global,
                channel_mode=channel_mode,
                rgb_channels=rgb_channels,
                rgb_label=rgb_label,
                channel_subset=channel_subset,
            )
            if wrapped.prefix not in seen_prefixes:
                seen_prefixes.add(wrapped.prefix)
                out.append(wrapped)
        elif isinstance(ext, OpenPhenomFeatureExtractor):
            wrapped = FOVOpenPhenomFeatureExtractor(
                backbone=ext,
                tile_grid=tile_grid,
                include_global=include_global,
                channel_subset=channel_subset,
            )
            if wrapped.prefix not in seen_prefixes:
                seen_prefixes.add(wrapped.prefix)
                out.append(wrapped)
    if not out:
        out = [
            FOVDINOv3ViTLFeatureExtractor(
                tile_grid=tile_grid,
                include_global=include_global,
                channel_mode=channel_mode or "bag_of_channels",
                rgb_channels=rgb_channels,
                rgb_label=rgb_label or "RGB",
                channel_subset=channel_subset,
            ),
            FOVOpenPhenomFeatureExtractor(
                tile_grid=tile_grid,
                include_global=include_global,
                channel_subset=channel_subset,
            ),
        ]
    return out


def extract_fov_level_dataframe(
    fovs: Sequence[FOV],
    extractors: Sequence[object],
) -> pd.DataFrame:
    """Run one or more FOV-level extractors across a sequence of FOVs (zero segmentation).

    Returns a tidy DataFrame with ``METADATA__FOV_Prefix`` + all concatenated FOV embeddings.
    """
    rows: List[Dict[str, object]] = []
    for fov in fovs:
        rec: Dict[str, object] = {"METADATA__FOV_Prefix": fov.prefix}
        for ext in extractors:
            rec.update(ext.extract_fov_embedding(fov))
        rows.append(rec)
    return pd.DataFrame(rows)


__all__ = [
    "EMBEDDING_MODES",
    "FOVTimmViTFeatureExtractor",
    "FOVDINOv3ViTLFeatureExtractor",
    "FOVDINOv3ViTHFeatureExtractor",
    "FOVDINOv2RegViTLFeatureExtractor",
    "FOVOpenPhenomFeatureExtractor",
    "build_fov_extractors",
    "extract_fov_level_dataframe",
]
