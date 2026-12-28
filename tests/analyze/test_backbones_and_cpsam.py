"""Unit tests for modern vision backbones (timm DINOv2-reg / DINOv3, OpenPhenom)
and Cellpose-SAM (native + isolated-subprocess bridge) integration.

No weights are downloaded and no GPU is needed: all backbones are lightweight mocks and the
Cellpose-SAM paths use fake `cellpose` models / a fake `cellpose` package for the worker.
"""

from __future__ import annotations

import os
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

pytest.importorskip("cellpose")  # segmentors.py imports cellpose at module import time

from paracell.config import SegmentationConfig, load_analysis_config  # noqa: E402
from paracell.feature_extraction import backbones, dfe  # noqa: E402
from paracell.feature_extraction.analysis import get_cell_analysis_classes  # noqa: E402
from paracell.feature_extraction.backbones import (  # noqa: E402
    BACKBONE_REGISTRY,
    DINOv2RegViTLFeatureExtractor,
    DINOv3ViTHFeatureExtractor,
    DINOv3ViTLFeatureExtractor,
    OpenPhenomFeatureExtractor,
    TimmViTFeatureExtractor,
    _ModelCache,
    list_available_backbones,
)
from paracell.manager import FOVManager  # noqa: E402
from paracell.paradata import FOV  # noqa: E402
from paracell.segmentation import segmentors  # noqa: E402
from paracell.segmentation.segmentors import (  # noqa: E402
    CellposeSAMSegmentor,
    DefaultCellposeSegmentor,
    ThreeChannelCellposeSegmentor,
)

EMBED_DIM = 16
REPO_ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------
# Fixtures / mocks
# ------------------------------------------------------------------------------------
def _make_fov(channels=("DAPI", "Cyan")) -> FOV:
    rng = np.random.default_rng(7)
    fov = FOV(prefix="A1--W00001--P00001--Z00002--T00000")
    H, W = 128, 128
    masks = np.zeros((H, W), dtype=np.int32)
    masks[10:42, 12:38] = 1
    masks[60:95, 50:100] = 2
    masks[0:3, 80:98] = 3  # thin edge cell
    fov.set_masks(masks)
    fov.set_outlines(masks.copy())
    for ch in channels:
        fov.channels[ch] = rng.integers(500, 40000, size=(H, W), dtype=np.uint16)
    return fov


class _TinyViT(nn.Module):
    """Deterministic mock timm ViT: ``forward`` -> CLS (B, D); ``forward_features`` -> (B, 1+P, D)."""

    num_prefix_tokens = 1

    def __init__(self, dim: int = EMBED_DIM):
        super().__init__()
        self.conv = nn.Conv2d(3, dim, kernel_size=16, stride=16)
        with torch.no_grad():
            w = torch.linspace(-0.5, 0.5, self.conv.weight.numel()).reshape_as(self.conv.weight)
            self.conv.weight.copy_(w)
            self.conv.bias.fill_(0.1)
        self.batch_sizes = []

    def forward_features(self, x):
        patches = self.conv(x).flatten(2).transpose(1, 2)  # (B, P, D)
        cls = patches.mean(dim=1, keepdim=True) + 1.0  # differs from patch mean on purpose
        return torch.cat([cls, patches], dim=1)

    def forward(self, x):
        self.batch_sizes.append(x.shape[0])
        return self.forward_features(x)[:, 0]


@pytest.fixture(autouse=True)
def _clean_model_cache():
    saved = dict(_ModelCache._models)
    _ModelCache._models.clear()
    yield
    _ModelCache._models.clear()
    _ModelCache._models.update(saved)


def _feat_matrix(df: pd.DataFrame, prefix: str) -> np.ndarray:
    return df[[c for c in df.columns if c.startswith(prefix)]].to_numpy(dtype=np.float64)


# ------------------------------------------------------------------------------------
# Registry / discovery
# ------------------------------------------------------------------------------------
def test_registry_contents_and_metadata():
    assert set(BACKBONE_REGISTRY) == {
        "DINOv2-Reg4-ViT-L",
        "DINOv3-ViT-L",
        "DINOv3-ViT-H",
        "OpenPhenom",
    }
    assert list_available_backbones() == sorted(BACKBONE_REGISTRY)
    for name, cls in BACKBONE_REGISTRY.items():
        assert cls.name == name
        assert cls.supports_fov_batch is True

    assert DINOv2RegViTLFeatureExtractor.model_name == "vit_large_patch14_reg4_dinov2.lvd142m"
    assert DINOv2RegViTLFeatureExtractor.prefix == "DINOV2_REG_VITL"
    assert DINOv3ViTLFeatureExtractor.model_name == "vit_large_patch16_dinov3.lvd1689m"
    assert DINOv3ViTLFeatureExtractor.prefix == "DINOV3_VITL"
    assert DINOv3ViTHFeatureExtractor.model_name == "vit_huge_plus_patch16_dinov3.lvd1689m"
    assert DINOv3ViTHFeatureExtractor.prefix == "DINOV3_VITH"
    assert OpenPhenomFeatureExtractor.prefix == "OPENPHENOM"
    assert DINOv2RegViTLFeatureExtractor().img_size == 224


def test_get_cell_analysis_classes_discovers_backbones():
    vision = pytest.importorskip("paracell.feature_extraction.vision")
    wanted = list(BACKBONE_REGISTRY)
    found = get_cell_analysis_classes([vision, dfe, backbones], wanted)
    assert {c.name for c in found} == set(wanted)
    assert len(found) == len(wanted)  # no duplicates from re-exported names

    # Existing extractors are still discoverable alongside.
    mixed = get_cell_analysis_classes(
        [vision, dfe, backbones], ["DINOv2", "RGBDINOv2", "OpenPhenom"]
    )
    assert {c.name for c in mixed} == {"DINOv2", "RGBDINOv2", "OpenPhenom"}

    # names=None must not blow up on any class lacking a `name`.
    all_classes = get_cell_analysis_classes([vision, dfe, backbones], None)
    assert TimmViTFeatureExtractor in all_classes


def test_pipeline_wires_backbones_module():
    pipeline = pytest.importorskip("paracell.pipeline")
    assert pipeline.backbones is backbones


# ------------------------------------------------------------------------------------
# TimmViTFeatureExtractor
# ------------------------------------------------------------------------------------
def test_generic_timm_requires_model_name_and_valid_pool_mode():
    with pytest.raises(ValueError, match="model_name"):
        TimmViTFeatureExtractor()
    with pytest.raises(ValueError, match="pool_mode"):
        DINOv3ViTLFeatureExtractor(pool_mode="max")
    ext = TimmViTFeatureExtractor(model_name="vit_small_patch16_224")
    assert ext.model_name == "vit_small_patch16_224"


def test_timm_cls_vs_cls_patch_mean_and_schema():
    fov = _make_fov(("DAPI", "Cyan"))
    FOVManager.construct_cells(fov)

    cls_ext = DINOv3ViTLFeatureExtractor(batch_size=4, pool_mode="cls")
    cls_ext.set_model_for_testing(_TinyViT())
    df_cls = cls_ext.extract_fov_dataframe(fov)

    assert list(df_cls["METADATA__OutlineIdx"]) == [1, 2, 3]
    assert df_cls.shape == (3, 1 + 2 * EMBED_DIM)
    assert df_cls.columns[1] == "DINOV3_VITL__DAPI_Feature_1"
    assert df_cls.columns[EMBED_DIM] == f"DINOV3_VITL__DAPI_Feature_{EMBED_DIM}"
    assert df_cls.columns[EMBED_DIM + 1] == "DINOV3_VITL__Cyan_Feature_1"
    assert df_cls.columns[-1] == f"DINOV3_VITL__Cyan_Feature_{EMBED_DIM}"
    assert all(df_cls[c].dtype == np.float32 for c in df_cls.columns[1:])

    pm_ext = DINOv3ViTLFeatureExtractor(batch_size=4, pool_mode="cls_patch_mean")
    pm_ext.set_model_for_testing(_TinyViT())
    df_pm = pm_ext.extract_fov_dataframe(fov)
    assert df_pm.shape == (3, 1 + 2 * 2 * EMBED_DIM)

    # Per channel: [cls(D) | patch_mean(D)]; cls half equals plain "cls" mode, and the
    # patch-mean half differs (mock CLS = patch mean + 1).
    cls_a = _feat_matrix(df_cls, "DINOV3_VITL__DAPI")
    pm_a = _feat_matrix(df_pm, "DINOV3_VITL__DAPI")
    assert pm_a.shape[1] == 2 * EMBED_DIM
    np.testing.assert_allclose(pm_a[:, :EMBED_DIM], cls_a, rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(pm_a[:, EMBED_DIM:], cls_a - 1.0, rtol=1e-5, atol=1e-3)


def test_timm_batched_matches_analyze_cell_fallback():
    fov = _make_fov(("DAPI", "FITC"))
    FOVManager.construct_cells(fov)
    ext = DINOv2RegViTLFeatureExtractor(batch_size=2)
    ext.set_model_for_testing(_TinyViT())
    df = ext.extract_fov_dataframe(fov)

    ref = _make_fov(("DAPI", "FITC"))
    FOVManager.construct_cells(ref)
    for cell in ref.cells:
        assert ext.analyze_cell(cell, ref) is True
    df_ref = ref.cells_to_df()

    cols = [c for c in df.columns if c.startswith("DINOV2_REG_VITL__")]
    assert len(cols) == 2 * EMBED_DIM
    np.testing.assert_allclose(
        _feat_matrix(df, "DINOV2_REG_VITL__"),
        _feat_matrix(df_ref, "DINOV2_REG_VITL__"),
        rtol=1e-5,
        atol=1e-3,
    )


def test_timm_empty_fov_returns_metadata_only_frame():
    fov = _make_fov()
    fov.set_masks(np.zeros((128, 128), dtype=np.int32))
    FOVManager.construct_cells(fov)
    ext = DINOv3ViTLFeatureExtractor()
    ext.set_model_for_testing(_TinyViT())
    df = ext.extract_fov_dataframe(fov)
    assert list(df.columns) == ["METADATA__OutlineIdx"] and len(df) == 0


class _OOMAbove(_TinyViT):
    """Raises CUDA OOM whenever a chunk is larger than `limit`."""

    def __init__(self, limit: int, always: bool = False):
        super().__init__()
        self.limit = limit
        self.always = always
        self.attempts = []

    def forward(self, x):
        self.attempts.append(x.shape[0])
        if self.always or x.shape[0] > self.limit:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (mock)")
        return super().forward(x)


def test_timm_oom_backoff_halves_batch_and_matches_unconstrained():
    fov = _make_fov(("DAPI", "Cyan"))  # 3 cells x 2 channels = 6 crops
    FOVManager.construct_cells(fov)

    ref = DINOv3ViTLFeatureExtractor(batch_size=64)
    ref.set_model_for_testing(_TinyViT())
    df_ref = ref.extract_fov_dataframe(fov)

    mock = _OOMAbove(limit=2)
    ext = DINOv3ViTLFeatureExtractor(batch_size=64)
    ext.set_model_for_testing(mock)
    df = ext.extract_fov_dataframe(fov)

    assert mock.attempts[0] == 6  # first try uses min(batch_size, n)
    assert max(b for b in mock.attempts[1:]) <= 3  # halved after OOM
    assert mock.batch_sizes and max(mock.batch_sizes) <= 2  # successful chunks respect limit
    np.testing.assert_allclose(
        _feat_matrix(df, "DINOV3_VITL__"),
        _feat_matrix(df_ref, "DINOV3_VITL__"),
        rtol=1e-5,
        atol=1e-3,
    )


def test_timm_oom_at_batch_size_one_is_raised():
    fov = _make_fov(("DAPI",))
    FOVManager.construct_cells(fov)
    mock = _OOMAbove(limit=0, always=True)
    ext = DINOv3ViTLFeatureExtractor(batch_size=4)
    ext.set_model_for_testing(mock)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        ext.extract_fov_dataframe(fov)
    assert mock.attempts[-1] == 1


def test_timm_non_oom_runtime_error_is_not_swallowed():
    class Boom(_TinyViT):
        def forward(self, x):
            raise RuntimeError("shape mismatch")

    fov = _make_fov(("DAPI",))
    FOVManager.construct_cells(fov)
    ext = DINOv3ViTLFeatureExtractor()
    ext.set_model_for_testing(Boom())
    with pytest.raises(RuntimeError, match="shape mismatch"):
        ext.extract_fov_dataframe(fov)


# ------------------------------------------------------------------------------------
# OpenPhenomFeatureExtractor
# ------------------------------------------------------------------------------------
class _MockMAE(nn.Module):
    """Mimics the released MAEModel: ``predict(x)`` -> (B, 384) aggregate, or (B, C*384) when
    ``return_channelwise_embeddings`` is set (here as a predict kwarg)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("w", torch.linspace(0.1, 1.0, 384))
        self.seen = []

    def predict(self, x, return_channelwise_embeddings: bool = False):
        self.seen.append((tuple(x.shape), x.dtype))
        per_chan = x.float().mean(dim=(2, 3)).unsqueeze(-1) * self.w  # (B, C, 384)
        if return_channelwise_embeddings:
            return per_chan.reshape(x.shape[0], -1)
        return per_chan.mean(dim=1)


class _MockMAEAttrSwitch(nn.Module):
    """Same, but the switch is a model attribute (as in the released HF MAEModel)."""

    def __init__(self):
        super().__init__()
        self.return_channelwise_embeddings = False
        self.register_buffer("w", torch.linspace(0.1, 1.0, 384))

    def predict(self, x):
        per_chan = x.float().mean(dim=(2, 3)).unsqueeze(-1) * self.w
        if self.return_channelwise_embeddings:
            return per_chan.reshape(x.shape[0], -1)
        return per_chan.mean(dim=1)


@pytest.mark.parametrize("n_chan", [1, 3, 5])
def test_openphenom_aggregate_vs_channelwise_columns(n_chan):
    chans = ["DNA", "ER", "AGP", "Mito", "RNA"][:n_chan]
    fov = _make_fov(chans)
    FOVManager.construct_cells(fov)

    mock = _MockMAE()
    agg = OpenPhenomFeatureExtractor(batch_size=2, return_channelwise_embeddings=False)
    agg.set_model_for_testing(mock)
    df_agg = agg.extract_fov_dataframe(fov)
    assert df_agg.shape == (3, 1 + 384)
    assert df_agg.columns[1] == "OPENPHENOM__Feature_1"
    assert df_agg.columns[-1] == "OPENPHENOM__Feature_384"
    assert list(df_agg["METADATA__OutlineIdx"]) == [1, 2, 3]
    shape, dtype = mock.seen[0]
    assert shape[1:] == (n_chan, 256, 256) and dtype == torch.uint8

    cw = OpenPhenomFeatureExtractor(batch_size=2, return_channelwise_embeddings=True)
    cw.set_model_for_testing(_MockMAE())
    df_cw = cw.extract_fov_dataframe(fov)
    assert df_cw.shape == (3, 1 + 384 * n_chan)
    assert df_cw.columns[1] == f"OPENPHENOM__{chans[0]}_Feature_1"
    assert df_cw.columns[-1] == f"OPENPHENOM__{chans[-1]}_Feature_384"

    # Mock aggregate == mean over per-channel blocks of the channelwise output.
    blocks = _feat_matrix(df_cw, "OPENPHENOM__").reshape(3, n_chan, 384)
    np.testing.assert_allclose(
        blocks.mean(axis=1), _feat_matrix(df_agg, "OPENPHENOM__"), rtol=1e-4, atol=1e-4
    )


def test_openphenom_attribute_switch_models_and_float32_input():
    fov = _make_fov(("DNA", "ER"))
    FOVManager.construct_cells(fov)
    ext = OpenPhenomFeatureExtractor(return_channelwise_embeddings=True, input_dtype="float32")
    ext.set_model_for_testing(_MockMAEAttrSwitch())
    df = ext.extract_fov_dataframe(fov)
    assert df.shape == (3, 1 + 2 * 384)


def test_openphenom_intensity_scaling_modes_and_analyze_cell():
    fov = _make_fov(("DNA", "ER"))
    FOVManager.construct_cells(fov)

    mock_fov, mock_cell = _MockMAE(), _MockMAE()
    fov_scaled = OpenPhenomFeatureExtractor(intensity_scaling="fov_p99_9")
    fov_scaled.set_model_for_testing(mock_fov)
    df_fov = fov_scaled.extract_fov_dataframe(fov)

    cell_scaled = OpenPhenomFeatureExtractor(intensity_scaling="cell_minmax")
    cell_scaled.set_model_for_testing(mock_cell)
    df_cell = cell_scaled.extract_fov_dataframe(fov)
    assert df_fov.shape == df_cell.shape
    assert not np.allclose(
        _feat_matrix(df_fov, "OPENPHENOM__"), _feat_matrix(df_cell, "OPENPHENOM__")
    )

    # analyze_cell fallback reproduces the batched row for the same cell.
    fov_scaled.set_model_for_testing(_MockMAE())
    cell = fov.cells[1]
    assert fov_scaled.analyze_cell(cell, fov) is True
    expected = _feat_matrix(df_fov, "OPENPHENOM__")[1]
    got = np.array([cell.get_statistic(f"OPENPHENOM__Feature_{i + 1}") for i in range(384)])
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)


def test_openphenom_invalid_args():
    with pytest.raises(ValueError):
        OpenPhenomFeatureExtractor(input_dtype="float16")
    with pytest.raises(ValueError):
        OpenPhenomFeatureExtractor(intensity_scaling="zscore")


def test_openphenom_oom_backoff():
    class OOMMae(_MockMAE):
        def __init__(self):
            super().__init__()
            self.attempts = []

        def predict(self, x, return_channelwise_embeddings=False):
            self.attempts.append(x.shape[0])
            if x.shape[0] > 1:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory (mock)")
            return super().predict(x, return_channelwise_embeddings)

    fov = _make_fov(("DNA", "ER"))
    FOVManager.construct_cells(fov)
    mock = OOMMae()
    ext = OpenPhenomFeatureExtractor(batch_size=8)
    ext.set_model_for_testing(mock)
    df = ext.extract_fov_dataframe(fov)
    assert df.shape == (3, 385)
    assert mock.attempts[0] == 3 and mock.attempts[-1] == 1


def test_openphenom_loader_mounts_snapshot_in_isolated_namespace(tmp_path, monkeypatch):
    """The loader must import ``huggingface_mae`` (with package-relative imports) from the
    snapshot dir under a private ``_paracell_openphenom_*`` namespace (retained for
    TorchDynamo / torch.compile tracing) without polluting top-level ``sys.modules``."""
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "helper.py").write_text("DIM = 384\n")
    (snap / "huggingface_mae.py").write_text(
        textwrap.dedent("""
        import torch.nn as nn
        from .helper import DIM

        class MAEModel(nn.Module):
            @classmethod
            def from_pretrained(cls, path):
                m = cls()
                m.loaded_from = str(path)
                m.dim = DIM
                return m
    """)
    )
    fake_hub = types.SimpleNamespace(snapshot_download=lambda repo_id, **_: str(snap))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf_cache"))

    before = set(sys.modules)
    try:
        model = backbones._load_openphenom_model()
        assert model.loaded_from == str(snap) and model.dim == 384
        added = set(sys.modules) - before
        assert "huggingface_mae" not in added and "helper" not in added
        assert any(m.startswith("_paracell_openphenom_") for m in added)
    finally:
        for mod_name in list(set(sys.modules) - before):
            if mod_name.startswith("_paracell_openphenom_"):
                sys.modules.pop(mod_name, None)


# ------------------------------------------------------------------------------------
# Cellpose-SAM: native mode
# ------------------------------------------------------------------------------------
class _FakeCPModel:
    """Fake ``cellpose.models.CellposeModel`` (v4 API): records ctor/eval kwargs."""

    last_init = None
    last_eval = None
    last_images = None

    def __init__(self, *args, **kwargs):
        type(self).last_init = kwargs

    def eval(self, x, **kwargs):
        type(self).last_eval = kwargs
        type(self).last_images = x
        masks, flows = [], []
        for im in x:
            h, w = im.shape[:2]
            m = np.zeros((h, w), dtype=np.int32)
            m[2:6, 2:6] = 1
            m[8:12, 8:12] = 2
            cellprob = np.full((h, w), -10.0, dtype=np.float32)
            cellprob[m > 0] = 10.0
            masks.append(m)
            flows.append([np.zeros((h, w, 3), np.uint8), np.zeros((2, h, w), np.float32), cellprob])
        return masks, flows, np.zeros((len(x), 256), np.float32)


@pytest.fixture
def native_cpsam(monkeypatch):
    _FakeCPModel.last_init = _FakeCPModel.last_eval = _FakeCPModel.last_images = None
    monkeypatch.setattr(segmentors.models, "CellposeModel", _FakeCPModel, raising=False)
    monkeypatch.setattr(segmentors, "_installed_cellpose_major", lambda: 4)
    monkeypatch.setattr(CellposeSAMSegmentor, "_use_gpu", staticmethod(lambda: False))


def test_cpsam_native_mode_v4_api(native_cpsam):
    seg = CellposeSAMSegmentor(
        channels=["DAPI", "Cyan", "FITC", "Cy3"], batch_size=4, params={"flow_threshold": 0.5}
    )
    assert seg._seg_chans == ["DAPI", "Cyan", "FITC"]  # capped at 3
    assert _FakeCPModel.last_init == {"pretrained_model": "cpsam", "gpu": False}

    fov = _make_fov(("DAPI", "Cyan", "FITC"))
    out = seg.segment_fov(fov)

    kwargs = _FakeCPModel.last_eval
    assert "channels" not in kwargs and "channel_axis" not in kwargs  # dropped in Cellpose v4
    assert kwargs["batch_size"] == 4 and kwargs["flow_threshold"] == 0.5
    assert _FakeCPModel.last_images[0].shape == (128, 128, 3)  # HWC, 3 channels

    assert out.masks.max() == 2
    np.testing.assert_array_equal(fov.masks, out.masks)
    assert out.outlines.shape == out.masks.shape
    assert out.mask_probabilities.shape == (2,) and np.all(out.mask_probabilities > 0.99)


def test_cpsam_native_single_channel_is_squeezed_to_2d(native_cpsam):
    seg = CellposeSAMSegmentor(channels=["DAPI"])
    seg.segment_fov(_make_fov(("DAPI",)))
    assert _FakeCPModel.last_images[0].shape == (128, 128)


def test_cpsam_native_requires_cellpose_v4_or_bridge(monkeypatch):
    monkeypatch.setattr(segmentors, "_installed_cellpose_major", lambda: 3)
    with pytest.raises(RuntimeError, match="external_python"):
        CellposeSAMSegmentor(channels=["DAPI"])


def test_cpsam_save_seg_output_roundtrip(native_cpsam, tmp_path):
    seg = CellposeSAMSegmentor(channels=["DAPI", "Cyan"], output_path=str(tmp_path))
    fov = _make_fov(("DAPI", "Cyan"))
    out = seg.segment_fov(fov)
    path = str(tmp_path / "x_seg.npz")
    seg.save_seg_output(out, path)
    assert os.path.exists(path)


def test_cpsam_deallocate_and_initialize(native_cpsam):
    seg = CellposeSAMSegmentor(channels=["DAPI"])
    assert seg.is_loaded()
    seg.deallocate()
    assert not seg.is_loaded()
    seg.initialize()
    assert seg.is_loaded()


# ------------------------------------------------------------------------------------
# Cellpose-SAM: subprocess bridge (real worker script + fake `cellpose` package)
# ------------------------------------------------------------------------------------
_FAKE_CELLPOSE_MODELS = textwrap.dedent("""
    import numpy as np

    class CellposeModel:
        def __init__(self, gpu=False, pretrained_model=None, **kw):
            assert pretrained_model == "cpsam", pretrained_model

        def eval(self, x, batch_size=8, **kw):
            assert "channels" not in kw
            masks, flows = [], []
            for im in x:
                if im.shape[:2] == (13, 13):
                    raise ValueError("boom: 13x13 not allowed")
                h, w = im.shape[:2]
                g = im if im.ndim == 2 else im[..., 0]
                m = (g > g.mean()).astype(np.int32)
                cp = np.where(m > 0, 8.0, -8.0).astype(np.float32)
                masks.append(m)
                flows.append([None, None, cp])
            return masks, flows, None
""")


@pytest.fixture
def fake_cellpose_env(tmp_path, monkeypatch):
    pkg = tmp_path / "fakepkgs" / "cellpose"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from . import models\n")
    (pkg / "models.py").write_text(_FAKE_CELLPOSE_MODELS)
    tmp_dir = tmp_path / "scratch_tmp"
    tmp_dir.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp_dir))
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(
            [str(tmp_path / "fakepkgs")]
            + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
        ),
    )
    monkeypatch.setattr(CellposeSAMSegmentor, "_use_gpu", staticmethod(lambda: False))
    return tmp_dir


def test_cpsam_bridge_protocol_end_to_end(fake_cellpose_env):
    seg = CellposeSAMSegmentor(
        channels=["DAPI", "Cyan"], external_python=sys.executable, params={"flow_threshold": 0.4}
    )
    bridge = seg._model
    assert isinstance(bridge, segmentors._CPSAMBridge)
    assert bridge._tmp_root.startswith(str(fake_cellpose_env))  # TMPDIR respected
    proc = bridge._proc
    assert proc.poll() is None

    fov = _make_fov(("DAPI", "Cyan"))
    out = seg.segment_fov(fov)
    assert out.masks.dtype == np.int32 and out.masks.shape == (128, 128)
    assert out.masks.max() == 1 and out.mask_probabilities.shape == (1,)
    np.testing.assert_array_equal(fov.masks, out.masks)
    assert out.outlines.shape == out.masks.shape
    assert os.listdir(bridge._tmp_root) == []  # per-request temp files cleaned up

    # Persistent worker: same process serves a second, multi-image request.
    fov2, fov3 = _make_fov(("DAPI", "Cyan")), _make_fov(("DAPI", "Cyan"))
    outs = seg.bulk_segment_fovs([fov2, fov3])
    assert len(outs) == 2 and seg._model._proc is proc and proc.poll() is None

    seg.deallocate()
    assert proc.poll() is not None
    assert not os.path.exists(bridge._tmp_root)
    assert not seg.is_loaded()


def test_cpsam_bridge_surfaces_worker_errors_and_survives(fake_cellpose_env):
    seg = CellposeSAMSegmentor(channels=["DAPI"], external_python=sys.executable)
    try:
        with pytest.raises(RuntimeError, match="boom: 13x13"):
            seg.segment_images([np.zeros((13, 13), dtype=np.uint16)])
        ok = seg.segment_images([np.arange(64, dtype=np.uint16).reshape(8, 8)])
        assert ok[0].masks.shape == (8, 8)
    finally:
        seg.deallocate()


def test_cpsam_bridge_startup_failure_is_reported(tmp_path):
    bad = tmp_path / "bad_worker.py"
    bad.write_text(
        "import json,sys\nprint(json.dumps({'ready': False, 'error': 'no cellpose v4'}))\n"
    )
    with pytest.raises(RuntimeError, match="no cellpose v4"):
        CellposeSAMSegmentor(
            channels=["DAPI"], external_python=sys.executable, worker_script=str(bad)
        )


def test_cpsam_bridge_worker_crash_is_reported(tmp_path):
    bad = tmp_path / "dies.py"
    bad.write_text(
        "import json,sys\nprint(json.dumps({'ready': True}), flush=True)\nsys.stdin.readline()\nsys.exit(3)\n"
    )
    seg = CellposeSAMSegmentor(
        channels=["DAPI"], external_python=sys.executable, worker_script=str(bad)
    )
    try:
        with pytest.raises(RuntimeError, match="exited unexpectedly"):
            seg.segment_images([np.zeros((8, 8), dtype=np.uint16)])
    finally:
        seg.deallocate()


def test_cpsam_bridge_rejects_save_flows():
    with pytest.raises(ValueError, match="save_flows"):
        CellposeSAMSegmentor(channels=["DAPI"], external_python=sys.executable, save_flows=True)


# ------------------------------------------------------------------------------------
# Config + create_segmentor dispatch / backward compatibility
# ------------------------------------------------------------------------------------
class _DummyCP:
    def __init__(self, *a, **k):
        self.kwargs = k


@pytest.fixture
def dummy_cellpose(monkeypatch):
    monkeypatch.setattr(segmentors.models, "CellposeModel", _DummyCP, raising=False)
    monkeypatch.setattr(segmentors, "_installed_cellpose_major", lambda: 4)


def _create_segmentor():
    pipeline = pytest.importorskip("paracell.pipeline")
    return pipeline.create_segmentor


def test_segmentation_config_new_fields_default(dummy_cellpose):
    cfg = SegmentationConfig(["DAPI", "Cyan", "FITC"], None, True, 8, 2, 100)  # legacy positional
    assert cfg.seg_backend == "cellpose3" and cfg.external_python is None


def test_create_segmentor_backward_compatible_without_seg_backend(dummy_cellpose):
    create = _create_segmentor()
    two_ch = create(SegmentationConfig(["Cyan", "DAPI", "FITC"], None, True, 8, 2, 30), "/tmp/out")
    assert type(two_ch) is DefaultCellposeSegmentor
    three_ch = create(
        SegmentationConfig(["DAPI", "Cyan", "FITC"], "/x/model.pt", True, 8, 2, 100), "/tmp/out"
    )
    assert type(three_ch) is ThreeChannelCellposeSegmentor

    # Legacy YAML node (raw OmegaConf, keys absent) behaves identically.
    from omegaconf import OmegaConf

    legacy = OmegaConf.create(
        {
            "channels": ["DAPI", "Cyan", "FITC"],
            "seg_model_path": "/x/model.pt",
            "save_compressed": True,
            "batch_size": 8,
            "load_workers": 2,
            "image_cell_diam": 100,
        }
    )
    assert type(create(legacy, "/tmp/out")) is ThreeChannelCellposeSegmentor


def test_repo_config_yaml_still_loads_and_dispatches(dummy_cellpose):
    create = _create_segmentor()
    cfg = load_analysis_config(str(REPO_ROOT / "config.yaml"))
    seg = create(cfg.segmentation_config, cfg.output_dir)
    expected = (
        ThreeChannelCellposeSegmentor
        if cfg.segmentation_config.seg_model_path is not None
        else DefaultCellposeSegmentor
    )
    assert type(seg) is expected


def test_create_segmentor_dispatches_cellpose_sam_native(dummy_cellpose):
    create = _create_segmentor()
    cfg = SegmentationConfig(
        ["DAPI", "Cyan", "FITC", "Cy3"], None, True, 8, 2, 100, seg_backend="cellpose_sam"
    )
    seg = create(cfg, "/tmp/out")
    assert isinstance(seg, CellposeSAMSegmentor) and seg.external_python is None
    assert seg._seg_chans == ["DAPI", "Cyan", "FITC"]
    assert seg._seg_dir == "/tmp/out" and seg.save_compressed is True


def test_create_segmentor_dispatches_cellpose_sam_bridge(fake_cellpose_env):
    create = _create_segmentor()
    cfg = SegmentationConfig(
        ["DAPI", "Cyan"],
        None,
        False,
        8,
        2,
        100,
        seg_backend="cellpose_sam",
        external_python=sys.executable,
    )
    seg = create(cfg, "/tmp/out")
    try:
        assert isinstance(seg._model, segmentors._CPSAMBridge)
        assert seg.external_python == sys.executable and seg.save_compressed is False
    finally:
        seg.deallocate()


def test_create_segmentor_unknown_backend(dummy_cellpose):
    create = _create_segmentor()
    cfg = SegmentationConfig(["DAPI"], None, True, 8, 2, 100, seg_backend="sam3")
    with pytest.raises(ValueError, match="seg_backend"):
        create(cfg, "/tmp/out")
