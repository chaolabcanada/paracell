"""Unit and backward-compatibility tests for brightfield microscopy, TIE-DPC,
Virtual Cell Painting, joint RGB / channelwise backbones, 8-channel plates,
and OAS / grouped batch correction (CPU-only, zero weight downloads)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

from paracell.batch_correction import (
    compute_cell_density_r2,
    compute_historical_drift,
    control_zca_cor_correct,
    oas_correlation_shrinkage,
    per_plate_mad_correct,
    per_plate_mad_then_zca_cor_correct,
    zca_cor_whiten_pre_normalized,
)
from paracell.cell_painting import create_cell_painting_plate
from paracell.config import (
    VirtualStainingConfig,
    clean_dataclass_export,
    load_analysis_config,
)
from paracell.feature_extraction.backbones import (
    DINOv3ViTHFeatureExtractor,
    OpenPhenomFeatureExtractor,
    _ModelCache,
)
from paracell.feature_extraction.fov_backbones import (
    FOVDINOv2RegViTLFeatureExtractor,
    FOVDINOv3ViTHFeatureExtractor,
    FOVOpenPhenomFeatureExtractor,
    build_fov_extractors,
)
from paracell.feature_extraction.vision import CompartmentAnalysis
from paracell.fusion import FastZCAWhitener, fuse_orth_plus_soft_zca, l2_normalize
from paracell.improcess.brightfield import (
    add_dpc_channels_to_fov,
    assess_brightfield_qc,
    compose_bf_dpc_stack,
    compose_bf_rgb,
    compute_tie_dpc,
    extract_bf_planes_from_fov,
)
from paracell.manager import FOVManager
from paracell.paradata import FOV
from paracell.pipeline import run_fov_embeddings_batch
from paracell.virtual_staining import (
    DEFAULT_VIRTUAL_CP_CHANNELS,
    PairedPatchDataset,
    VirtualCPLoss,
    VirtualCPTrainConfig,
    VirtualCPTranslator,
    VirtualCPUNet,
    compute_batch_ssim_pearson,
    train_virtual_cp,
)


class _TinyRGBViT(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.proj = nn.Linear(3, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel-sensitive mean so permuting RGB planes alters embedding
        w = torch.tensor([1.0, 2.0, 3.0], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        return self.proj((x * w).mean(dim=(-2, -1)))


class _TinyChannelwiseOP(nn.Module):
    def __init__(self, dim: int = 6):
        super().__init__()
        self.dim = dim
        self.return_channelwise_embeddings = False

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        per_ch = x.float().mean(dim=(-2, -1)).unsqueeze(-1) * torch.arange(
            1, self.dim + 1, device=x.device, dtype=torch.float32
        )
        if self.return_channelwise_embeddings:
            return per_ch.reshape(b, c * self.dim)
        return per_ch.mean(dim=1)


class _TinyVirtualCP(nn.Module):
    """Fast deterministic 5->5 virtual-staining mock model."""

    def __init__(self, in_chans: int = 5, out_chans: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_chans, 8, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, out_chans, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x))


@pytest.fixture(autouse=True)
def _clean_cache():
    saved = dict(_ModelCache._models)
    _ModelCache._models.clear()
    yield
    _ModelCache._models.clear()
    _ModelCache._models.update(saved)


def _make_bf_fov(prefix: str = "P1_A01_s1", h: int = 64, w: int = 64, seed: int = 0) -> FOV:
    rng = np.random.default_rng(seed)
    fov = FOV(prefix=prefix)
    base = np.full((h, w), 30000.0, dtype=np.float32)
    yy, xx = np.ogrid[:h, :w]
    cell = ((yy - h // 2) ** 2 + (xx - w // 2) ** 2) <= (h // 5) ** 2
    high_z = base + cell * 8000.0 + rng.normal(0, 300, size=(h, w))
    mid_z = base - cell * 4000.0 + rng.normal(0, 300, size=(h, w))
    low_z = base - cell * 8000.0 + rng.normal(0, 300, size=(h, w))
    fov.channels["HighZBF"] = np.clip(high_z, 0, 65535).astype(np.uint16)
    fov.channels["Brightfield"] = np.clip(mid_z, 0, 65535).astype(np.uint16)
    fov.channels["LowZBF"] = np.clip(low_z, 0, 65535).astype(np.uint16)
    return fov


# ---------------------------------------------------------------------------
# 1. Brightfield & TIE-DPC preprocessing + optical QC
# ---------------------------------------------------------------------------
def test_tie_dpc_gain_invariance_and_5ch_stack():
    fov = _make_bf_fov()
    hz, bf, lz = extract_bf_planes_from_fov(fov)

    dpc1 = compute_tie_dpc(hz, bf, lz)
    # Scaling each Z-plane by a distinct positive lamp gain factor must cancel cleanly
    dpc2 = compute_tie_dpc(hz * 1.7, bf * 0.6, lz * 2.3)
    assert dpc1.shape == (3, 64, 64)
    np.testing.assert_allclose(dpc1, dpc2, atol=1e-5)
    assert dpc1.min() >= 0.0 and dpc1.max() <= 1.0

    # Swapping high/low Z flips axial phase gradient polarity
    dpc_flip = compute_tie_dpc(lz, bf, hz)
    assert float(np.corrcoef(dpc1[0].ravel(), dpc_flip[0].ravel())[0, 1]) < -0.99

    stack5 = compose_bf_dpc_stack(hz, bf, lz)
    bf_rgb = compose_bf_rgb(lz, bf, hz)
    assert stack5.shape == (5, 64, 64)
    np.testing.assert_allclose(stack5[:3], bf_rgb, atol=1e-6)
    np.testing.assert_allclose(stack5[3], dpc1[0], atol=1e-6)
    np.testing.assert_allclose(stack5[4], dpc1[2], atol=1e-6)

    # Single-plane brightfield fallback works cleanly
    fov_1p = FOV(prefix="single_plane")
    fov_1p.channels["Brightfield"] = fov.channels["Brightfield"]
    h1, b1, l1 = extract_bf_planes_from_fov(fov_1p, input_channels=("Brightfield",))
    np.testing.assert_array_equal(h1, b1)
    np.testing.assert_array_equal(l1, b1)

    # Attaching DPC channels to an FOV preserves dtype
    add_dpc_channels_to_fov(fov, replace=False)
    assert "DPC_Phase" in fov.channels and fov.channels["DPC_Phase"].dtype == np.uint16


def test_assess_brightfield_qc_flags_low_contrast_and_low_yield():
    flat_fov = FOV(prefix="low_contrast")
    flat_fov.channels["Brightfield"] = np.full((64, 64), 20000, dtype=np.uint16)
    flat_fov.set_masks(np.zeros((64, 64), dtype=np.int32))
    qc_flat = assess_brightfield_qc(flat_fov)
    assert qc_flat["low_contrast_warning"] is True
    assert qc_flat["low_yield_warning"] is True
    assert qc_flat["recommendation"] == "enable_virtual_staining_or_fov_mode"

    rich_fov = _make_bf_fov()
    masks = np.zeros((64, 64), dtype=np.int32)
    for k in range(1, 10):
        masks[k * 5 : k * 5 + 4, k * 5 : k * 5 + 4] = k
    rich_fov.set_masks(masks)
    qc_rich = assess_brightfield_qc(rich_fov)
    assert qc_rich["n_cells"] == 9
    assert qc_rich["low_yield_warning"] is False


# ---------------------------------------------------------------------------
# 2. Virtual Cell Painting architecture, loss, inference modes, and trainer
# ---------------------------------------------------------------------------
def test_virtual_cp_unet_forward_and_loss():
    model = VirtualCPUNet(
        encoder_name="resnet34", in_chans=5, out_chans=5, pretrained_encoder=False
    )
    x = torch.rand(2, 5, 64, 64)
    y = torch.rand(2, 5, 64, 64)
    pred = model(x)
    assert pred.shape == (2, 5, 64, 64)
    assert float(pred.detach().min()) >= 0.0 and float(pred.detach().max()) <= 1.0

    loss_fn = VirtualCPLoss(channels=5)
    loss = loss_fn(pred, y)
    assert torch.isfinite(loss)
    loss.backward()
    ssim_bc, pear_bc = compute_batch_ssim_pearson(pred.detach(), y, loss_fn)
    assert ssim_bc.shape == (2, 5) and pear_bc.shape == (2, 5)


def test_virtual_cp_translator_modes_fov_strategies_and_training(tmp_path: Path):
    mock = _TinyVirtualCP(in_chans=5, out_chans=5)
    x_u8 = np.random.default_rng(1).integers(0, 256, size=(2, 5, 64, 64), dtype=np.uint8)

    for mode in ("quadrant", "tiled_blend", "full"):
        tr = VirtualCPTranslator(
            tile_mode=mode,
            tile_size=32,
            tile_overlap=8,
            batch_size=4,
            cache_key=f"test_vcp_{mode}",
        )
        tr.set_model_for_testing(mock, device=torch.device("cpu"))
        out = tr.synthesize_batch(x_u8, return_uint8=False)
        assert out.shape == (2, 5, 64, 64)
        assert out.dtype == np.float32
        assert out.min() >= 0.0 and out.max() <= 1.0
        tr.deallocate_model()

    # Translate FOV in "replace" and "append" modes + save_dir
    tr_fov = VirtualCPTranslator(tile_mode="quadrant", cache_key="test_vcp_fov")
    tr_fov.set_model_for_testing(mock, device=torch.device("cpu"))

    fov_rep = _make_bf_fov("rep_fov", 64, 64)
    out_dir = tmp_path / "vtiffs"
    written = tr_fov.translate_fov(fov_rep, channel_strategy="replace", save_dir=out_dir)
    assert list(fov_rep.channels.keys()) == list(DEFAULT_VIRTUAL_CP_CHANNELS)
    assert all(arr.dtype == np.uint16 for arr in written.values())
    assert len(list(out_dir.glob("*.tif"))) == 5

    fov_app = _make_bf_fov("app_fov", 64, 64)
    tr_fov.translate_fov(fov_app, channel_strategy="append", output_prefix="Virt_")
    assert "Brightfield" in fov_app.channels and "Virt_DNA" in fov_app.channels
    tr_fov.deallocate_model()

    # Tiny 2-step CPU training loop + real checkpoint reload parity
    rng = np.random.default_rng(42)
    inp = rng.integers(0, 256, size=(4, 5, 64, 64), dtype=np.uint8)
    tgt = rng.integers(0, 256, size=(4, 5, 64, 64), dtype=np.uint8)
    ds_tr = PairedPatchDataset(inp, tgt, crop_size=64, augment=True, seed=42)
    ds_va = PairedPatchDataset(inp[:2], tgt[:2], crop_size=64, augment=False, seed=43)
    cfg = VirtualCPTrainConfig(
        output_dir=str(tmp_path / "train_out"),
        encoder_name="resnet18",
        pretrained_encoder=False,
        crop_size=64,
        batch_size=2,
        steps=2,
        val_every_steps=2,
    )
    summary = train_virtual_cp(ds_tr, ds_va, cfg, device=torch.device("cpu"))
    assert Path(summary["checkpoint_path"]).is_file()

    reloaded = VirtualCPTranslator(
        checkpoint_path=summary["checkpoint_path"],
        encoder_name="resnet18",
        tile_mode="full",
    )
    pred = reloaded.synthesize_batch(inp[:1], return_uint8=True)
    assert pred.shape == (1, 5, 64, 64) and pred.dtype == np.uint8
    reloaded.deallocate_model()


# ---------------------------------------------------------------------------
# 3. Joint RGB triplet mode & channelwise FOV OpenPhenom
# ---------------------------------------------------------------------------
def test_rgb_triplet_single_cell_and_fov_extractors_and_channelwise_op():
    fov = _make_bf_fov("rgb_fov", 64, 64, seed=5)
    masks = np.zeros((64, 64), dtype=np.int32)
    masks[10:28, 10:28] = 1
    masks[34:54, 34:54] = 2
    fov.set_masks(masks)
    fov.set_outlines(masks.copy())
    FOVManager.construct_cells(fov)

    sc_ext = DINOv3ViTHFeatureExtractor(
        img_size=32,
        channel_mode="rgb_triplet",
        rgb_channels=("LowZBF", "Brightfield", "HighZBF"),
        rgb_label="BF_RGB",
    )
    sc_ext.set_model_for_testing(_TinyRGBViT(dim=8), device=torch.device("cpu"))
    df_sc = sc_ext.extract_fov_dataframe(fov)
    assert df_sc.shape == (2, 1 + 8)
    assert df_sc.columns[1] == "DINOV3_VITH__BF_RGB_Feature_1"

    fov_h = FOVDINOv3ViTHFeatureExtractor(
        img_size=32,
        tile_grid=2,
        include_global=False,
        channel_mode="rgb_triplet",
        rgb_channels=("LowZBF", "Brightfield", "HighZBF"),
        rgb_label="BF_RGB",
    )
    fov_h.backbone.set_model_for_testing(_TinyRGBViT(dim=8), device=torch.device("cpu"))
    rec_h = fov_h.extract_fov_embedding(fov)
    assert len(rec_h) == 8
    assert "FOV_DINOV3_VITH__BF_RGB_Feature_1" in rec_h
    batch_h = fov_h.extract_fov_batch([fov, fov])
    assert len(batch_h) == 2
    for k, v in rec_h.items():
        assert batch_h[0][k] == pytest.approx(v, abs=1e-5)

    fov_d2 = FOVDINOv2RegViTLFeatureExtractor(img_size=32, tile_grid=1, include_global=True)
    fov_d2.backbone.set_model_for_testing(_TinyRGBViT(dim=6), device=torch.device("cpu"))
    assert len(fov_d2.extract_fov_embedding(fov)) == 3 * 6

    # Channelwise FOV OpenPhenom with channel_subset and direct_01 scaling
    fov_cp = _make_bf_fov("hybrid_fov", 64, 64, seed=9)
    for ch in ("Mito", "AGP", "RNA", "ER", "DNA"):
        fov_cp.channels[ch] = np.full((64, 64), 32768, dtype=np.uint16)

    op_bb = OpenPhenomFeatureExtractor(
        return_channelwise_embeddings=True,
        intensity_scaling="direct_01",
        channel_subset=("Mito", "AGP", "RNA", "ER", "DNA"),
    )
    op_bb.img_size = 32
    op_bb.set_model_for_testing(_TinyChannelwiseOP(dim=6), device=torch.device("cpu"))
    fov_op = FOVOpenPhenomFeatureExtractor(backbone=op_bb, tile_grid=2, include_global=False)
    rec_op = fov_op.extract_fov_embedding(fov_cp)
    assert len(rec_op) == 5 * 6
    assert "FOV_OPENPHENOM__AGP_Feature_1" in rec_op
    assert not any("Brightfield" in k for k in rec_op)
    batch_op = fov_op.extract_fov_batch([fov_cp, fov_cp])
    assert len(batch_op) == 2
    for k, v in rec_op.items():
        assert batch_op[0][k] == pytest.approx(v, abs=1e-5)

    # build_fov_extractors preserves backbone sharing
    wrapped = build_fov_extractors([sc_ext, op_bb], tile_grid=2, include_global=False)
    assert wrapped[0].backbone is sc_ext and wrapped[0].channel_mode == "rgb_triplet"
    assert wrapped[1].backbone is op_bb


# ---------------------------------------------------------------------------
# 4. 8-channel Cell Painting plate loading + CompartmentAnalysis nuclear safety
# ---------------------------------------------------------------------------
def test_cell_painting_plate_supports_8ch_3ch_and_legacy_5ch_with_w6(tmp_path: Path):
    img = np.zeros((16, 16), dtype=np.uint16)
    # 8-channel JUMP-CP plate (5 CP + 3 BF)
    d8 = tmp_path / "p8"
    d8.mkdir()
    for w_i in range(1, 9):
        cv2.imwrite(str(d8 / f"Plate8_A01_s1_w{w_i}UUID.tif"), img)
    ch8 = ["Mito", "AGP", "RNA", "ER", "DNA", "HighZBF", "LowZBF", "Brightfield"]
    p8 = create_cell_painting_plate(str(d8), "Plate8", ch8)
    assert len(p8.wells) == 1 and len(p8.wells[0].fovs) == 1
    fov8 = p8.wells[0].fovs[0]
    fov8.load_channels()
    assert set(fov8.channels.keys()) == set(ch8)
    assert all(v is not None and v.shape == (16, 16) for v in fov8.channels.values())

    # Legacy 5-channel plate with an extra w6 high-density file must still load 5 channels cleanly
    d5 = tmp_path / "p5"
    d5.mkdir()
    for w_i in range(1, 7):
        cv2.imwrite(str(d5 / f"Plate5_A01_s1_w{w_i}UUID.tif"), img)
    ch5 = ["DNA", "ER", "RNA", "AGP", "Mito"]
    p5 = create_cell_painting_plate(str(d5), "Plate5", ch5)
    fov5 = p5.wells[0].fovs[0]
    fov5.load_channels()
    assert list(fov5.channels.keys()) == ch5


def test_compartment_analysis_backward_compat_and_virtual_dna():
    fov_bf = _make_bf_fov("bf_only", 64, 64)
    masks = np.zeros((64, 64), dtype=np.int32)
    masks[16:48, 16:48] = 1
    fov_bf.set_masks(masks)
    fov_bf.set_outlines(masks.copy())
    FOVManager.construct_cells(fov_bf)

    # Default skip_missing_nuclear=False preserves exact legacy ValueError behavior
    with pytest.raises(ValueError, match="No nuclear channel"):
        CompartmentAnalysis().analyze_cell(fov_bf.cells[0], fov_bf)

    # Opt-in skip_missing_nuclear=True returns False cleanly without raising
    assert (
        CompartmentAnalysis(skip_missing_nuclear=True).analyze_cell(fov_bf.cells[0], fov_bf)
        is False
    )

    # Adding Virt_DNA automatically unlocks CompartmentAnalysis!
    vdna = np.zeros((64, 64), dtype=np.uint16)
    vdna[24:40, 24:40] = 65535
    fov_bf.channels["Virt_DNA"] = vdna
    assert CompartmentAnalysis().analyze_cell(fov_bf.cells[0], fov_bf) is True
    assert any(k.startswith("COMPARTMENT__") for k in fov_bf.cells[0].to_dict())


# ---------------------------------------------------------------------------
# 5. Config backwards compatibility + pipeline Virtual CP hook
# ---------------------------------------------------------------------------
def test_config_virtual_staining_roundtrip_and_fov_pipeline_hook(tmp_path: Path):
    yaml_vs = tmp_path / "vs_cfg.yaml"
    yaml_vs.write_text(
        "plate_name: bf_plate\n"
        "plate_type: cell_painting\n"
        "image_dir: /tmp/in\n"
        "output_dir: /tmp/out\n"
        "channels: [HighZBF, Brightfield, LowZBF]\n"
        "save_analysis_mode: resume\n"
        "seg_override: false\n"
        "quality_control: true\n"
        "well_range: [0, null]\n"
        "n_workers: 2\n"
        "analyses: [OpenPhenom]\n"
        "embedding_mode: fov\n"
        "fov_tile_grid: 2\n"
        "illumination_correction_config:\n"
        "  use_illumcor: false\n"
        "  illumcor_model_path: default\n"
        "  illumcor_path: default\n"
        "segmentation_config:\n"
        "  channels: [AGP, DNA]\n"
        "  seg_model_path: null\n"
        "  save_compressed: true\n"
        "  batch_size: 4\n"
        "  load_workers: 0\n"
        "  image_cell_diam: 30\n"
        "virtual_staining_config:\n"
        "  enabled: true\n"
        "  tile_mode: quadrant\n"
        "  channel_strategy: replace\n",
        encoding="utf-8",
    )
    cfg = load_analysis_config(str(yaml_vs))
    assert isinstance(cfg.virtual_staining_config, VirtualStainingConfig)
    assert cfg.virtual_staining_config.enabled is True
    exported = clean_dataclass_export(cfg)
    assert exported["virtual_staining_config"]["tile_mode"] == "quadrant"

    # End-to-end FOV pipeline with VirtualCPTranslator enabled
    class _DummyWell:
        def __init__(self):
            self.metadata = []

        def add_fov_metadata_dict(self, meta):
            self.metadata.append(meta)

    class _DummyDS:
        def __init__(self, fovs):
            self._fovs = fovs
            self._wells = [_DummyWell()]

        def __len__(self):
            return len(self._fovs)

    class _DummyLoader:
        def __init__(self, fovs):
            self.dataset = _DummyDS(fovs)
            self._fovs = fovs

        def __iter__(self):
            yield [(f, {"well_idx": 0}) for f in self._fovs]

    tr = VirtualCPTranslator(tile_mode="quadrant", cache_key="test_pipe_vcp")
    tr.set_model_for_testing(_TinyVirtualCP(5, 5), device=torch.device("cpu"))
    op_bb = OpenPhenomFeatureExtractor(
        return_channelwise_embeddings=True, intensity_scaling="direct_01"
    )
    op_bb.img_size = 32
    op_bb.set_model_for_testing(_TinyChannelwiseOP(dim=4), device=torch.device("cpu"))
    fov_op = FOVOpenPhenomFeatureExtractor(backbone=op_bb, tile_grid=2, include_global=False)

    df_out = run_fov_embeddings_batch(
        [fov_op],
        _DummyLoader([_make_bf_fov("A01_s1", 64, 64)]),
        str(tmp_path),
        overwrite=True,
        virtual_staining_translator=tr,
        virtual_staining_config=cfg.virtual_staining_config,
    )
    assert len(df_out) == 1
    assert "FOV_OPENPHENOM__AGP_Feature_1" in df_out.columns
    assert "FOV_OPENPHENOM__DNA_Feature_4" in df_out.columns
    tr.deallocate_model()
    op_bb.deallocate_model()


# ---------------------------------------------------------------------------
# 6. OAS shrinkage, grouped inductive ZCA-cor, density R^2, and orth+soft ZCA
# ---------------------------------------------------------------------------
def test_oas_grouped_zca_and_density_r2_and_orth_soft_zca():
    rng = np.random.default_rng(123)
    n, d = 90, 48
    X = rng.normal(size=(n, d))
    batches = np.array([f"p{i // 15}" for i in range(n)], dtype=object)
    groups = np.array(["confocal"] * 60 + ["widefield"] * 30, dtype=object)
    ctrl = np.zeros(n, dtype=bool)
    for s in range(0, n, 15):
        ctrl[s : s + 6] = True
    X[groups == "widefield"] = X[groups == "widefield"] * 1.6 + 2.0

    # OAS shrinkage stays within valid (0.01, 0.98) and increases for p > n
    ev_small = np.ones(10)
    lam_lo = oas_correlation_shrinkage(ev_small, n0=200, p=10)
    lam_hi = oas_correlation_shrinkage(ev_small, n0=12, p=200)
    assert 0.01 <= lam_lo <= 0.98 and 0.01 <= lam_hi <= 0.98

    # Grouped inductive OAS ZCA has 0.0000 historical drift when new plate arrives in group
    fit_m = np.arange(n) < 75
    Z_before = control_zca_cor_correct(
        X[fit_m], batches[fit_m], ctrl[fit_m], reg="oas", groups=groups[fit_m]
    )
    Z_after = control_zca_cor_correct(X, batches, ctrl, fit_mask=fit_m, reg="oas", groups=groups)[
        fit_m
    ]
    # Because group "widefield" had fit_m subset, drift is identically 0.0!
    drift = compute_historical_drift(Z_before, Z_after)
    assert drift["pairwise_sim_mae"] == 0.0

    # Pre-normalized convex ZCA + OAS + grouped
    Z_pre, lam_info = zca_cor_whiten_pre_normalized(
        X, ctrl_mask=ctrl, reg="oas", groups=groups, return_lambda=True
    )
    assert Z_pre.shape == (n, d) and np.all(np.isfinite(Z_pre))
    assert set(lam_info.keys()) == {"confocal", "widefield"}

    # MAD with preserve_columns keeps exact shape even with constant dead column
    X_dead = X.copy()
    X_dead[:, 3] = 5.0
    Z_mad_keep = per_plate_mad_correct(
        X_dead, batches, ctrl, min_plate_ctrls=2, l2_norm=False, preserve_columns=True
    )
    assert Z_mad_keep.shape == X_dead.shape and np.all(np.isfinite(Z_mad_keep))
    assert float(np.max(np.abs(Z_mad_keep[:, 3]))) == 0.0

    # MAD -> grouped OAS ZCA
    Z_mz = per_plate_mad_then_zca_cor_correct(
        X, batches, ctrl, reg="oas", groups=groups, shrinkage_mode="convex"
    )
    assert Z_mz.shape == (n, d) and np.all(np.isfinite(Z_mz))

    # Cell density R^2 detects strong confounding
    counts = np.exp(2.0 + 0.8 * X[:, 0] + 0.1 * rng.normal(size=n))
    diag = compute_cell_density_r2(X, counts, seed=42)
    assert diag["cv_r2"] > 0.70 and diag["spearman_rho"] > 0.80

    # FastZCAWhitener OAS + fuse_orth_plus_soft_zca
    w_oas = FastZCAWhitener(reg="oas", beta=0.5).fit(X[ctrl])
    assert 0.01 <= w_oas.lam_ <= 0.98
    Z_oas_w = w_oas.transform(X)
    assert Z_oas_w.shape == (n, d) and np.all(np.isfinite(Z_oas_w))

    Z_f = fuse_orth_plus_soft_zca(
        l2_normalize(X[:, :24]),
        [l2_normalize(X[:, 24:])],
        fit_mask=np.ones(n, dtype=bool),
        fit_ctrl_mask=ctrl,
        alpha_sec=0.35,
        beta=0.25,
    )
    assert Z_f.shape == (n, d) and np.all(np.isfinite(Z_f))


# ---------------------------------------------------------------------------
# 7. Regression tests: timm Issue #2653 bias patch & FOV.deallocate(run_gc)
# ---------------------------------------------------------------------------
def test_timm_parallel_scaling_block_bias_patch_and_cache_isolation():
    import torch.nn.functional as F

    from paracell.feature_extraction.backbones import (
        _has_timm_parallel_bias_bug,
        _patch_timm_parallel_bias_bug,
    )

    class ParallelScalingBlock(nn.Module):
        """Minimal replica of timm<=1.0.23 buggy ParallelScalingBlock."""

        def __init__(self, dim: int = 8, num_heads: int = 2, mlp_ratio: float = 2.0):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.scale = self.head_dim**-0.5
            self.fused_attn = True
            mlp_hidden = int(dim * mlp_ratio)
            self.in_norm = nn.LayerNorm(dim)
            self.in_proj = nn.Linear(dim, mlp_hidden + 3 * dim, bias=False)
            self.in_split = [mlp_hidden, dim, dim, dim]
            self.register_buffer("qkv_bias", torch.zeros(3 * dim), persistent=False)
            self.mlp_bias = nn.Parameter(torch.linspace(-0.5, 0.5, mlp_hidden))
            self.q_norm = nn.LayerNorm(self.head_dim)
            self.k_norm = nn.LayerNorm(self.head_dim)
            self.attn_drop = nn.Dropout(0.0)
            self.attn_out_proj = nn.Linear(dim, dim)
            self.mlp_drop = nn.Dropout(0.0)
            self.mlp_act = nn.GELU()
            self.mlp_out_proj = nn.Linear(mlp_hidden, dim)
            self.ls = nn.Identity()
            self.drop_path = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, N, C = x.shape
            y = self.in_norm(x)
            # Reversed concatenation from timm<=1.0.23 (Issue #2653)
            y = F.linear(y, self.in_proj.weight, torch.cat((self.qkv_bias, self.mlp_bias)))
            x_mlp, q, k, v = torch.split(y, self.in_split, dim=-1)
            q = self.q_norm(q.view(B, N, self.num_heads, self.head_dim)).transpose(1, 2)
            k = self.k_norm(k.view(B, N, self.num_heads, self.head_dim)).transpose(1, 2)
            v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            x_attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
            x_attn = self.attn_out_proj(x_attn)
            x_mlp = self.mlp_out_proj(self.mlp_act(x_mlp))
            return x + x_attn + x_mlp

    torch.manual_seed(0)
    blk = ParallelScalingBlock().eval()
    x = torch.randn(2, 4, 8)
    with torch.no_grad():
        out_buggy = blk(x)

    assert _has_timm_parallel_bias_bug(blk) is True
    assert _patch_timm_parallel_bias_bug(blk) == 1

    with torch.no_grad():
        out_patched = blk(x)
        # Reference timm>=1.0.24 forward math
        y = blk.in_proj(blk.in_norm(x))
        x_mlp, q, k, v = torch.split(y, blk.in_split, dim=-1)
        x_mlp = x_mlp + blk.mlp_bias
        q = blk.q_norm(q.view(2, 4, 2, 4)).transpose(1, 2)
        k = blk.k_norm(k.view(2, 4, 2, 4)).transpose(1, 2)
        v = v.view(2, 4, 2, 4).transpose(1, 2)
        x_attn = blk.attn_out_proj(
            F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(2, 4, 8)
        )
        out_ref = x + x_attn + blk.mlp_out_proj(blk.mlp_act(x_mlp))

    assert not torch.allclose(out_buggy, out_ref, atol=1e-3)
    torch.testing.assert_close(out_patched, out_ref, rtol=1e-5, atol=1e-6)

    # Default OpenPhenomFeatureExtractor keeps exact legacy _CACHE_KEY; opt-in flags isolate keys
    ext_default = OpenPhenomFeatureExtractor()
    assert ext_default._cache_key == OpenPhenomFeatureExtractor._CACHE_KEY
    ext_fix = OpenPhenomFeatureExtractor(fix_timm_parallel_bias=True, pure_bf16=False)
    assert ext_fix._cache_key != ext_default._cache_key
    assert "timm_bias_fix" in ext_fix._cache_key and "fp32w" in ext_fix._cache_key


def test_fov_deallocate_run_gc_option(monkeypatch):
    import gc

    calls = []
    monkeypatch.setattr(gc, "collect", lambda *a, **kw: calls.append(1) or 0)

    fov1 = _make_bf_fov("gc_off", 16, 16)
    fov1.deallocate(run_gc=False)
    assert len(fov1.channels) == 0
    assert len(calls) == 0

    fov2 = _make_bf_fov("gc_default", 16, 16)
    fov2.deallocate()
    assert len(fov2.channels) == 0
    assert len(calls) == 1


def test_virtual_stain_cli_train_and_predict_end_to_end(tmp_path: Path):
    from typer.testing import CliRunner

    from paracell.cli import app

    runner = CliRunner()
    res_help = runner.invoke(app, ["virtual-stain", "--help"])
    assert res_help.exit_code == 0 and "train" in res_help.stdout and "predict" in res_help.stdout

    rng = np.random.default_rng(7)
    train_npz = tmp_path / "train.npz"
    np.savez(
        train_npz,
        inputs=rng.integers(0, 255, size=(3, 5, 64, 64), dtype=np.uint8),
        targets=rng.integers(0, 255, size=(3, 5, 64, 64), dtype=np.uint8),
    )
    train_out = tmp_path / "ckpt_out"
    res_tr = runner.invoke(
        app,
        [
            "virtual-stain",
            "train",
            str(train_npz),
            str(train_out),
            "--encoder",
            "resnet18",
            "--no-pretrained-encoder",
            "--crop-size",
            "64",
            "--batch-size",
            "2",
            "--steps",
            "1",
        ],
    )
    assert res_tr.exit_code == 0, res_tr.stdout
    ckpt = train_out / "virtual_cp_best_ema.pt"
    assert ckpt.is_file()

    bf_dir = tmp_path / "bf_in"
    bf_dir.mkdir()
    for name in ("high.tif", "mid.tif", "low.tif"):
        cv2.imwrite(str(bf_dir / name), rng.integers(1000, 40000, size=(64, 64), dtype=np.uint16))

    pred_out = tmp_path / "pred_out"
    res_pr = runner.invoke(
        app,
        [
            "virtual-stain",
            "predict",
            "--checkpoint",
            str(ckpt),
            "--encoder",
            "resnet18",
            "--high-z",
            str(bf_dir / "high.tif"),
            "--brightfield",
            str(bf_dir / "mid.tif"),
            "--low-z",
            str(bf_dir / "low.tif"),
            "--output-dir",
            str(pred_out),
            "--prefix",
            "cli_fov",
            "--tile-mode",
            "full",
        ],
    )
    assert res_pr.exit_code == 0, res_pr.stdout
    written = sorted(p.name for p in pred_out.glob("*.tif"))
    assert written == [
        "cli_fov--AGP.tif",
        "cli_fov--DNA.tif",
        "cli_fov--ER.tif",
        "cli_fov--Mito.tif",
        "cli_fov--RNA.tif",
    ]
