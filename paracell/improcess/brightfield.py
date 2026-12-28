"""Brightfield multi-Z preprocessing, Transport-of-Intensity DPC, and optical QC.

Provides reusable, label-free brightfield preprocessing primitives that plug cleanly
into Paracell's FOV representation, virtual staining translator, and foundation
vision backbones without altering existing fluorescence workflows:

* ``robust_scale_01``: Percentile-clipped linear normalization to ``[0, 1]``.
* ``compose_bf_rgb``: 3-plane brightfield pseudo-RGB stack ``[LowZBF, Brightfield, HighZBF]``.
* ``compute_tie_dpc``: Gain-normalized Transport-of-Intensity Digital Phase Contrast
  ``[axial phase gradient, in-focus absorption, defocus curvature]``.
* ``compose_bf_dpc_stack``: Non-redundant 5-channel ``[LowZBF, Brightfield, HighZBF,
  DPC_phase, DPC_curv]`` input tensor for Virtual Cell Painting translation.
* ``assess_brightfield_qc``: Optical contrast and segmentation-yield guardrail for
  detecting low-contrast widefield brightfield dropout.

References
----------

* Teague, M. R. (1983). Deterministic phase retrieval: a Green's function solution.
  *Journal of the Optical Society of America*, 73(11), 1434-1441.
  https://doi.org/10.1364/JOSA.73.001434
* Tian, L., & Waller, L. (2015). Quantitative differential phase contrast imaging in an
  LED array microscope. *Optics Express*, 23(9), 11394-11403.
  https://doi.org/10.1364/OE.23.011394
* Harrison, P. J., Gupta, A., Rietdijk, J., et al. (2023). Evaluating the utility of
  brightfield image data for mechanism of action prediction. *PLOS Computational
  Biology*, 19(7), e1011323. https://doi.org/10.1371/journal.pcbi.1011323
* Cross-Zamirski, J. O., Mouchet, E., Williams, G., Schönlieb, C.-B., Turkki, R., &
  Wang, Y. (2022). Label-free prediction of cell painting from brightfield images.
  *Scientific Reports*, 12, 10001. https://doi.org/10.1038/s41598-022-12914-x
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from paracell.paradata import FOV

DEFAULT_BF_Z_CHANNELS: Tuple[str, str, str] = ("HighZBF", "Brightfield", "LowZBF")


def robust_scale_01(
    img: np.ndarray,
    p_low: float = 0.5,
    p_high: float = 99.5,
) -> np.ndarray:
    """Clip a 2D image to ``[p_low, p_high]`` percentiles and scale linearly to ``[0, 1]``."""
    arr = np.asarray(img, dtype=np.float32)
    lo, hi = np.percentile(arr, (p_low, p_high))
    span = float(hi - lo)
    if not np.isfinite(span) or span < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    out = (arr - float(lo)) / span
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def _median_normalize(img: np.ndarray) -> np.ndarray:
    """Normalize a linear brightfield plane by its positive FOV median to cancel gain drift."""
    arr = np.asarray(img, dtype=np.float32)
    med = float(np.median(arr))
    if not np.isfinite(med) or med <= 1e-6:
        mu = float(np.mean(arr))
        med = mu if (np.isfinite(mu) and mu > 1e-6) else 1.0
    return arr / np.float32(med)


def compose_bf_rgb(
    low_z: np.ndarray,
    brightfield: np.ndarray,
    high_z: np.ndarray,
    p_low: float = 0.5,
    p_high: float = 99.5,
) -> np.ndarray:
    """Stack 3 brightfield Z-planes into a ``(3, H, W)`` float32 pseudo-RGB array in ``[0, 1]``.

    Channel order is ``[LowZBF, Brightfield, HighZBF]`` so axial focus asymmetry maps
    directly onto RGB color channels for pretrained vision transformers (DINOv2/DINOv3).
    """
    return np.stack(
        [
            robust_scale_01(low_z, p_low=p_low, p_high=p_high),
            robust_scale_01(brightfield, p_low=p_low, p_high=p_high),
            robust_scale_01(high_z, p_low=p_low, p_high=p_high),
        ],
        axis=0,
    ).astype(np.float32, copy=False)


def compute_tie_dpc(
    high_z: np.ndarray,
    brightfield: np.ndarray,
    low_z: np.ndarray,
    eps: float = 1e-4,
    p_low: float = 0.5,
    p_high: float = 99.5,
) -> np.ndarray:
    """Compute physics-informed Transport-of-Intensity Digital Phase Contrast ``(3, H, W)``.

    Each Z-plane is first normalized by its positive FOV median (``I_z~ = I_z / median(I_z)``),
    canceling inter-plane lamp gain drift while preserving multiplicative shading cancellation
    in the normalized axial difference:

    * ``ch0``: ``robust_scale_01((I_H~ - I_L~) / (I_H~ + I_L~ + eps))`` (axial phase gradient)
    * ``ch1``: ``robust_scale_01(I_BF~)`` (in-focus brightfield absorption)
    * ``ch2``: ``robust_scale_01(0.5 * (I_H~ + I_L~) - I_BF~)`` (defocus axial curvature)
    """
    nh = _median_normalize(high_z)
    nb = _median_normalize(brightfield)
    nl = _median_normalize(low_z)

    eps_f = float(max(eps, 1e-8))
    dpc_phase = (nh - nl) / np.maximum(nh + nl + eps_f, eps_f)
    dpc_curv = 0.5 * (nh + nl) - nb
    return np.stack(
        [
            robust_scale_01(dpc_phase, p_low=p_low, p_high=p_high),
            robust_scale_01(nb, p_low=p_low, p_high=p_high),
            robust_scale_01(dpc_curv, p_low=p_low, p_high=p_high),
        ],
        axis=0,
    ).astype(np.float32, copy=False)


def compose_bf_dpc_stack(
    high_z: np.ndarray,
    brightfield: np.ndarray,
    low_z: np.ndarray,
    eps: float = 1e-4,
    p_low: float = 0.5,
    p_high: float = 99.5,
) -> np.ndarray:
    """Build the 5-channel ``(5, H, W)`` float32 Virtual CP input tensor in ``[0, 1]``.

    Channel layout matches ``VirtualCPUNet(in_chans=5)``:
    ``[LowZBF, Brightfield, HighZBF, DPC_phase, DPC_curv]``.
    """
    bf_rgb = compose_bf_rgb(low_z, brightfield, high_z, p_low=p_low, p_high=p_high)
    dpc_rgb = compute_tie_dpc(high_z, brightfield, low_z, eps=eps, p_low=p_low, p_high=p_high)
    return np.concatenate([bf_rgb, dpc_rgb[[0, 2]]], axis=0).astype(np.float32, copy=False)


def extract_bf_planes_from_fov(
    fov: FOV,
    input_channels: Sequence[str] = DEFAULT_BF_Z_CHANNELS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``(high_z, brightfield, low_z)`` arrays from a Paracell ``FOV``.

    Supports:

    * 3-plane Z-stacks ordered ``(high_z, brightfield, low_z)`` (default).
    * 1-plane brightfield FOVs (replicates the single plane into all 3 Z slots so
      downstream 3-ch / 5-ch translators still execute gracefully, with zero phase gradient).
    """
    chans = list(input_channels)
    if len(chans) == 1:
        name = chans[0]
        if name not in fov.channels:
            raise KeyError(
                f"Brightfield channel {name!r} not found in FOV {fov.prefix!r} ({list(fov.channels)})"
            )
        plane = np.asarray(fov.get_channel(name), dtype=np.float32)
        return plane, plane, plane
    if len(chans) == 3:
        missing = [c for c in chans if c not in fov.channels]
        if missing:
            raise KeyError(
                f"Brightfield channels {missing} not found in FOV {fov.prefix!r} "
                f"(available: {list(fov.channels)})"
            )
        return (
            np.asarray(fov.get_channel(chans[0]), dtype=np.float32),
            np.asarray(fov.get_channel(chans[1]), dtype=np.float32),
            np.asarray(fov.get_channel(chans[2]), dtype=np.float32),
        )
    raise ValueError(
        f"input_channels must specify 1 (single-plane) or 3 (high_z, brightfield, low_z) channels; "
        f"got {len(chans)} ({chans!r})."
    )


def add_dpc_channels_to_fov(
    fov: FOV,
    input_channels: Sequence[str] = DEFAULT_BF_Z_CHANNELS,
    output_names: Tuple[str, str, str] = ("DPC_Phase", "DPC_Absorption", "DPC_Curvature"),
    eps: float = 1e-4,
    replace: bool = False,
) -> FOV:
    """Compute TIE-DPC planes and attach them to ``fov.channels`` matching the FOV dtype."""
    high_z, bf, low_z = extract_bf_planes_from_fov(fov, input_channels=input_channels)
    dpc_rgb = compute_tie_dpc(high_z, bf, low_z, eps=eps)
    ref_dtype = next(iter(fov.channels.values())).dtype if fov.channels else np.uint16
    scale = 255.0 if ref_dtype == np.uint8 else 65535.0
    out_dtype = np.uint8 if ref_dtype == np.uint8 else np.uint16

    if replace:
        fov.channels.clear()
        fov.processed_channels.clear()

    for name, plane in zip(output_names, dpc_rgb):
        fov.channels[name] = np.clip(np.rint(plane * scale), 0, scale).astype(out_dtype)
    return fov


def assess_brightfield_qc(
    fov: FOV,
    bf_channel: Optional[str] = None,
    masks: Optional[np.ndarray] = None,
    min_contrast_iqr: float = 0.015,
    min_edge_energy: float = 0.012,
    min_cells_warn: int = 5,
) -> Dict[str, Any]:
    """Compute optical-contrast and segmentation-yield QC diagnostics for a brightfield FOV.

    Flags low-contrast widefield brightfield acquisitions where raw brightfield instance
    segmentation can collapse, recommending either ``virtual_staining`` or segmentation-free
    ``embedding_mode='fov'``.
    """
    if not fov.channels:
        raise ValueError(f"FOV {fov.prefix!r} has no loaded channels.")
    if bf_channel is None:
        for cand in ("Brightfield", "BF", "HighZBF", "LowZBF"):
            if cand in fov.channels:
                bf_channel = cand
                break
        if bf_channel is None:
            bf_channel = next(iter(fov.channels.keys()))
    if bf_channel not in fov.channels:
        raise KeyError(f"Channel {bf_channel!r} not in FOV {fov.prefix!r}.")

    raw = np.asarray(fov.get_channel(bf_channel), dtype=np.float32)
    med = float(np.median(raw))
    denom = med if (np.isfinite(med) and med > 1e-6) else max(float(np.max(raw)), 1.0)
    norm_raw = raw / denom
    q25, q75 = np.percentile(norm_raw, (25.0, 75.0))
    contrast_iqr = float(q75 - q25)

    img01 = robust_scale_01(raw)
    gx = cv2.Sobel(img01, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img01, cv2.CV_32F, 0, 1, ksize=3)
    edge_energy = float(np.mean(np.hypot(gx, gy)))
    lap_var = float(cv2.Laplacian(img01, cv2.CV_32F).var())

    active_masks = masks if masks is not None else fov.masks
    n_cells: Optional[int] = int(active_masks.max()) if active_masks is not None else None
    low_contrast = (contrast_iqr < min_contrast_iqr) or (edge_energy < min_edge_energy)
    low_yield = (n_cells is not None) and (n_cells < min_cells_warn)

    recommendation = "ok"
    if low_yield or low_contrast:
        recommendation = "enable_virtual_staining_or_fov_mode"

    return {
        "channel": bf_channel,
        "contrast_iqr": round(contrast_iqr, 6),
        "edge_energy": round(edge_energy, 6),
        "laplacian_var": round(lap_var, 6),
        "n_cells": n_cells,
        "low_contrast_warning": bool(low_contrast),
        "low_yield_warning": bool(low_yield),
        "recommendation": recommendation,
    }


__all__ = [
    "DEFAULT_BF_Z_CHANNELS",
    "robust_scale_01",
    "compose_bf_rgb",
    "compute_tie_dpc",
    "compose_bf_dpc_stack",
    "extract_bf_planes_from_fov",
    "add_dpc_channels_to_fov",
    "assess_brightfield_qc",
]
