"""Unit & parity tests for batched GPU deep feature extraction and Parquet QC:
- Single-pass find_objects cell construction parity with legacy get_bbox
- Edge-crop centre_paste warning fix on thin (3, 18, 3) HWC crops
- RGBDINOv2 distinct 5-channel optical colour mapping (FITC vs Cy3 fixed)
- Batched FOV-level DINOv2 & RGBDINOv2 extraction parity vs cell-by-cell reference
- PyTorch 2.x SDPA monkey-patch mathematical equivalence on Attention blocks
- Direct Parquet per-FOV write + run_quality_control merge with *_deep.parquet
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from paracell.feature_extraction.dfe import (
    DINOV2FeatureExtractor,
    DINOv2Singleton,
    RGBDINOv2FeatureExtractor,
    _patch_dinov2_sdpa,
)
from paracell.improcess import manipulation as manip
from paracell.improcess import ops
from paracell.manager import FOVManager
from paracell.paradata import FOV
from paracell.pipeline import run_quality_control


class _DeterministicTinyBackbone(nn.Module):
    """Lightweight deterministic mock ViT returning 16-dim embeddings from (B, 3, 224, 224)."""

    def __init__(self, embed_dim: int = 16):
        super().__init__()
        self.conv = nn.Conv2d(3, embed_dim, kernel_size=16, stride=16, bias=True)
        nn.init.constant_(self.conv.bias, 0.1)
        with torch.no_grad():
            w = torch.linspace(-0.5, 0.5, self.conv.weight.numel()).reshape_as(self.conv.weight)
            self.conv.weight.copy_(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).mean(dim=(2, 3))


class _MockAttention(nn.Module):
    """Mirrors DINOv2 MemEffAttention interface for SDPA equivalence testing."""

    def __init__(self, dim: int = 32, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor, attn_bias=None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = (
            self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


def _make_synthetic_fov() -> FOV:
    rng = np.random.default_rng(123)
    fov = FOV(prefix="A1--W00001--P00001--Z00002--T00000")
    H, W = 128, 128
    masks = np.zeros((H, W), dtype=np.int32)
    masks[10:42, 12:38] = 1
    masks[60:95, 50:100] = 2
    # Thin edge cell (height=3, width=18) reproducing the exact (3, 18, 3) case
    masks[0:3, 80:98] = 3
    fov.set_masks(masks)
    fov.set_outlines(masks.copy())

    for ch in ["DAPI", "Cyan", "Cy3", "Cy5", "FITC"]:
        fov.channels[ch] = rng.integers(500, 40000, size=(H, W), dtype=np.uint16)
    return fov


def test_find_objects_construct_cells_matches_legacy_bbox():
    fov = _make_synthetic_fov()
    probs = np.array([0.95, 0.88, 0.72], dtype=np.float32)
    FOVManager.construct_cells(fov, probs)
    assert len(fov.cells) == 3

    for cell in fov.cells:
        idx = cell.outline_idx
        legacy_mask = manip.get_single_idx(fov.masks, idx, dtype=np.uint8)
        legacy_bbox = manip.get_bbox(legacy_mask)
        legacy_crop = ops.cropped_img(legacy_mask, legacy_bbox)
        assert cell.bbox == legacy_bbox
        np.testing.assert_array_equal(cell.mask, legacy_crop)
        assert np.isclose(cell.get_statistic("METADATA__Segmentation_Probability"), probs[idx - 1])


def test_centre_paste_no_false_warning_on_thin_edge_crop(caplog):
    thin_hwc = np.zeros((3, 18, 3), dtype=np.float32)
    with caplog.at_level(logging.WARNING):
        out = ops.centre_paste(thin_hwc, thin_hwc, mode="dynamic")
    assert out.shape == (19, 19, 3)
    assert "Image may not in the correct format" not in caplog.text


def test_rgbdinov2_distinct_five_channel_colours():
    ext = RGBDINOv2FeatureExtractor()
    chao_vals = list(ext.chao_lab_colour_dict.values())
    cp_vals = list(ext.cell_painting_colour_dict.values())
    assert len(set(chao_vals)) == 5, f"Duplicate Chao Lab colours: {ext.chao_lab_colour_dict}"
    assert len(set(cp_vals)) == 5, (
        f"Duplicate Cell Painting colours: {ext.cell_painting_colour_dict}"
    )
    assert ext.chao_lab_colour_dict["FITC"] != ext.chao_lab_colour_dict["Cy3"]


def test_sdpa_patch_exact_equivalence():
    torch.manual_seed(0)
    mod = _MockAttention(dim=32, num_heads=4).eval()
    x = torch.randn(4, 17, 32)
    with torch.inference_mode():
        y_ref = mod(x)

    class MemEffAttention(_MockAttention):
        pass

    mod2 = MemEffAttention(dim=32, num_heads=4).eval()
    mod2.load_state_dict(mod.state_dict())
    n_patched = _patch_dinov2_sdpa(mod2)
    assert n_patched == 1
    with torch.inference_mode():
        y_sdpa = mod2(x)
    assert torch.allclose(y_ref, y_sdpa, atol=1e-5)


def test_batched_dinov2_and_rgbdinov2_parity_vs_cell_by_cell():
    backbone = _DeterministicTinyBackbone(embed_dim=16)
    DINOv2Singleton.set_model_for_testing(backbone, device=torch.device("cpu"))
    try:
        fov_batch = _make_synthetic_fov()
        FOVManager.construct_cells(fov_batch)
        ext = DINOV2FeatureExtractor(batch_size=4)
        df_batch = ext.extract_fov_dataframe(fov_batch)
        assert len(df_batch) == 3
        assert df_batch.shape[1] == 1 + 5 * 16
        assert list(df_batch["METADATA__OutlineIdx"]) == [1, 2, 3]

        # Compare against legacy cell-by-cell analyze_cell
        fov_ref = _make_synthetic_fov()
        FOVManager.construct_cells(fov_ref)
        for cell in fov_ref.cells:
            ext.analyze_cell(cell, fov_ref)
        df_ref = fov_ref.cells_to_df()

        feat_cols = [c for c in df_batch.columns if c.startswith("DINO__")]
        A = df_batch[feat_cols].to_numpy(dtype=np.float64)
        B = df_ref[feat_cols].to_numpy(dtype=np.float64)
        # Cosine similarity across batched cv2 linear resize vs torchvision bilinear resize > 0.999
        for i in range(len(A)):
            cos = float(np.dot(A[i], B[i]) / (np.linalg.norm(A[i]) * np.linalg.norm(B[i])))
            assert cos > 0.999, f"Cell {i} DINOv2 cosine parity dropped to {cos}"

        # RGBDINOv2 batched parity
        rgb_ext = RGBDINOv2FeatureExtractor(batch_size=2)
        df_rgb_batch = rgb_ext.extract_fov_dataframe(fov_batch)
        assert len(df_rgb_batch) == 3
        assert df_rgb_batch.shape[1] == 1 + 16
        for cell in fov_ref.cells:
            rgb_ext.analyze_cell(cell, fov_ref)
        df_rgb_ref = fov_ref.cells_to_df()
        rgb_cols = [c for c in df_rgb_batch.columns if c.startswith("RGBDINO__")]
        R_A = df_rgb_batch[rgb_cols].to_numpy(dtype=np.float64)
        R_B = df_rgb_ref[rgb_cols].to_numpy(dtype=np.float64)
        for i in range(len(R_A)):
            cos = float(np.dot(R_A[i], R_B[i]) / (np.linalg.norm(R_A[i]) * np.linalg.norm(R_B[i])))
            assert cos > 0.999, f"Cell {i} RGBDINOv2 cosine parity dropped to {cos}"
    finally:
        DINOv2Singleton.deallocate_model()


def test_direct_parquet_and_qc_deep_merge(tmp_path):
    fov = _make_synthetic_fov()
    FOVManager.construct_cells(fov)
    for cell in fov.cells:
        cell.add_statistic("BASIC_SHAPE__Area", float(cell.mask.sum()))

    cell_pq = os.path.join(tmp_path, f"{fov.prefix}_cells.parquet")
    fov.to_parquet(cell_pq)
    assert os.path.exists(cell_pq)

    deep_df = pd.DataFrame(
        {
            "METADATA__OutlineIdx": [1, 2, 3],
            "DINO__DAPI_Feature_1": np.array([0.1, 0.2, 0.3], dtype=np.float32),
            "RGBDINO__Feature_1": np.array([1.1, 1.2, 1.3], dtype=np.float32),
        }
    )
    deep_pq = os.path.join(tmp_path, f"{fov.prefix}_deep.parquet")
    deep_df.to_parquet(deep_pq, index=False)

    run_quality_control(str(tmp_path))
    all_pq = os.path.join(tmp_path, "all_cells.parquet")
    plate_pq = os.path.join(tmp_path, "plate_cells.parquet")
    assert os.path.exists(all_pq)
    assert os.path.exists(plate_pq)
    assert not os.path.exists(cell_pq)
    assert not os.path.exists(deep_pq)

    df_all = pd.read_parquet(all_pq)
    assert len(df_all) == 3
    assert "BASIC_SHAPE__Area" in df_all.columns
    assert "DINO__DAPI_Feature_1" in df_all.columns
    assert "RGBDINO__Feature_1" in df_all.columns
    np.testing.assert_allclose(
        df_all["DINO__DAPI_Feature_1"].to_numpy(), [0.1, 0.2, 0.3], atol=1e-6
    )
