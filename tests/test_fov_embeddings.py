"""Unit tests for Paracell's segmentation-free FOV-level embedding mode (CPU-only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from paracell.config import (
    AnalysisPipelineConfig,
    IlluminationCorrectionConfig,
    SegmentationConfig,
)
from paracell.feature_extraction.backbones import (
    DINOv3ViTLFeatureExtractor,
    OpenPhenomFeatureExtractor,
)
from paracell.feature_extraction.fov_backbones import (
    EMBEDDING_MODES,
    FOVDINOv3ViTLFeatureExtractor,
    FOVOpenPhenomFeatureExtractor,
    build_fov_extractors,
    extract_fov_level_dataframe,
)
from paracell.paradata import FOV
from paracell.pipeline import run_fov_embeddings_batch


class _MockViT(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.dim = dim
        self.proj = nn.Linear(3, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.mean(dim=(-2, -1)))


class _MockOpenPhenom(nn.Module):
    def __init__(self, dim: int = 6):
        super().__init__()
        self.dim = dim
        self.return_channelwise_embeddings = False

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        base = x.float().mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1)
        return base.expand(b, self.dim)


def _make_unsegmented_fov(prefix: str, seed: int = 0) -> FOV:
    rng = np.random.default_rng(seed)
    fov = FOV(prefix=prefix)
    for ch in ("DNA", "ER", "RNA", "AGP", "Mito"):
        fov.channels[ch] = (rng.random((128, 128)) * 65535.0).astype(np.uint16)
    # Explicitly verify zero segmentation masks exist!
    assert fov.masks is None
    return fov


def test_fov_mode_extracts_dinov3_and_openphenom_without_segmentation():
    assert set(EMBEDDING_MODES) == {"single_cell", "fov", "both"}
    d3_fov = FOVDINOv3ViTLFeatureExtractor(img_size=32, tile_grid=2, include_global=True)
    d3_fov.backbone.set_model_for_testing(_MockViT(dim=8), device=torch.device("cpu"))

    op_fov = FOVOpenPhenomFeatureExtractor(tile_grid=2, include_global=True)
    op_fov.backbone.img_size = 32
    op_fov.backbone.set_model_for_testing(_MockOpenPhenom(dim=6), device=torch.device("cpu"))

    try:
        fovs = [_make_unsegmented_fov("A01_s1", 1), _make_unsegmented_fov("A01_s2", 2)]
        df = extract_fov_level_dataframe(fovs, [d3_fov, op_fov])
        assert len(df) == 2
        assert list(df["METADATA__FOV_Prefix"]) == ["A01_s1", "A01_s2"]
        d3_cols = [c for c in df.columns if c.startswith("FOV_DINOV3_VITL__")]
        op_cols = [c for c in df.columns if c.startswith("FOV_OPENPHENOM__")]
        assert len(d3_cols) == 5 * 8
        assert len(op_cols) == 6
        assert np.all(np.isfinite(df[d3_cols + op_cols].to_numpy(dtype=np.float64)))
    finally:
        d3_fov.backbone.deallocate_model()
        op_fov.backbone.deallocate_model()


def test_fov_global_only_vs_tiled_shapes_match():
    d3_global = FOVDINOv3ViTLFeatureExtractor(img_size=32, tile_grid=1, include_global=True)
    d3_global.backbone.set_model_for_testing(_MockViT(dim=4), device=torch.device("cpu"))
    try:
        fov = _make_unsegmented_fov("B02_s1", 3)
        rec = d3_global.extract_fov_embedding(fov)
        assert len(rec) == 5 * 4
        assert all(np.isfinite(v) for v in rec.values())
    finally:
        d3_global.backbone.deallocate_model()


def test_build_fov_extractors_reuses_backbone_instances_zero_duplicate_vram():
    d3 = DINOv3ViTLFeatureExtractor(img_size=32)
    op = OpenPhenomFeatureExtractor()
    wrapped = build_fov_extractors([d3, op], tile_grid=2)
    assert len(wrapped) == 2
    assert wrapped[0].backbone is d3
    assert wrapped[1].backbone is op
    assert wrapped[0].prefix == "FOV_DINOV3_VITL"
    assert wrapped[1].prefix == "FOV_OPENPHENOM"


def test_config_validates_embedding_mode():
    seg_cfg = SegmentationConfig(
        channels=["DNA", "ER"],
        seg_model_path=None,
        save_compressed=True,
        batch_size=4,
        load_workers=0,
        image_cell_diam=30,
    )
    illum_cfg = IlluminationCorrectionConfig(
        use_illumcor=False,
        illumcor_model_path=None,
        illumcor_path="default",
    )
    for mode in ("single_cell", "fov", "both"):
        cfg = AnalysisPipelineConfig(
            plate_name="P1",
            plate_type="cell_painting",
            image_dir="/tmp/in",
            output_dir="/tmp/out",
            channels=["DNA", "ER"],
            save_analysis_mode="resume",
            seg_override=False,
            quality_control=True,
            well_range=(0, None),
            n_workers=1,
            analyses=None,
            illumination_correction_config=illum_cfg,
            segmentation_config=seg_cfg,
            embedding_mode=mode,
            fov_tile_grid=2,
        )
        assert cfg.embedding_mode == mode

    with pytest.raises(ValueError, match="embedding_mode"):
        AnalysisPipelineConfig(
            plate_name="P1",
            plate_type="cell_painting",
            image_dir="/tmp/in",
            output_dir="/tmp/out",
            channels=["DNA", "ER"],
            save_analysis_mode="resume",
            seg_override=False,
            quality_control=True,
            well_range=(0, None),
            n_workers=1,
            analyses=None,
            illumination_correction_config=illum_cfg,
            segmentation_config=seg_cfg,
            embedding_mode="invalid_mode",  # type: ignore[arg-type]
        )


def test_run_fov_embeddings_batch_atomic_write_and_resume(tmp_path):
    class _DummyWell:
        def __init__(self):
            self.metadata = []

        def add_fov_metadata_dict(self, meta):
            self.metadata.append(meta)

    class _DummyDataset:
        def __init__(self, fovs):
            self._fovs = fovs
            self._wells = [_DummyWell()]

        def __len__(self):
            return len(self._fovs)

    class _DummyLoader:
        def __init__(self, fovs):
            self.dataset = _DummyDataset(fovs)
            self._fovs = fovs

        def __iter__(self):
            yield [(f, {"well_idx": 0}) for f in self._fovs]

    class _CountingExtractor:
        def __init__(self, inner):
            self.inner = inner
            self.calls = 0

        def extract_fov_embedding(self, fov):
            self.calls += 1
            return self.inner.extract_fov_embedding(fov)

    d3_fov = FOVDINOv3ViTLFeatureExtractor(img_size=32, tile_grid=1, include_global=True)
    d3_fov.backbone.set_model_for_testing(_MockViT(dim=4), device=torch.device("cpu"))
    counter = _CountingExtractor(d3_fov)
    try:
        fov1 = _make_unsegmented_fov("A01_s1", 10)
        df1 = run_fov_embeddings_batch(
            [counter], _DummyLoader([fov1]), str(tmp_path), overwrite=False
        )
        assert counter.calls == 1
        assert list(df1["METADATA__FOV_Prefix"]) == ["A01_s1"]

        # Resume with A01_s1 (cached) + A01_s2 (new): must only compute A01_s2!
        fov1_again = _make_unsegmented_fov("A01_s1", 10)
        fov2 = _make_unsegmented_fov("A01_s2", 20)
        df2 = run_fov_embeddings_batch(
            [counter], _DummyLoader([fov1_again, fov2]), str(tmp_path), overwrite=False
        )
        assert counter.calls == 2
        assert list(df2["METADATA__FOV_Prefix"]) == ["A01_s1", "A01_s2"]

        reloaded = pd.read_parquet(tmp_path / "fov_embeddings.parquet")
        assert len(reloaded) == 2
        assert list(reloaded["METADATA__FOV_Prefix"]) == ["A01_s1", "A01_s2"]
    finally:
        d3_fov.backbone.deallocate_model()
