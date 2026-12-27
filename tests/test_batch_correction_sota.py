"""Unit tests for Paracell's batch-correction SOTA suite (paracell/batch_correction.py)."""

from __future__ import annotations

import numpy as np

from paracell.batch_correction import (
    combat_eb_correct,
    compute_batch_ilisi,
    compute_batch_probe_auroc,
    compute_historical_drift,
    control_zca_cor_correct,
    harmony_correct,
    harmony_train_only_project,
    mad_zca_then_harmony_correct,
    per_plate_mad_correct,
    per_plate_mad_then_zca_cor_correct,
    raw_zscore_correct,
    zca_cor_then_harmony_correct,
)


def _make_synthetic_batch_data(n_per_batch: int = 120, d: int = 32, seed: int = 0):
    """Multi-subpopulation biological manifold + additive & multiplicative batch shifts."""
    rng = np.random.default_rng(seed)
    X_parts, b_parts, y_parts, ctrl_parts = [], [], [], []
    # Shared multi-dimensional biological clusters (control cluster 0 vs 2 perturbation subtypes 1, 2)
    centers = rng.normal(scale=2.5, size=(3, d))
    n_c = n_per_batch // 3

    for b_idx, (shift_scale, mult_scale) in enumerate([(0.0, 1.0), (1.4, 1.2), (-1.4, 0.85)]):
        b_shift = rng.normal(loc=shift_scale, scale=0.4, size=d)
        b_mult = rng.uniform(0.9, 1.1, size=d) * mult_scale
        xb_list, yb_list, cb_list = [], [], []
        for ci in range(3):
            xb_list.append(
                (centers[ci][None, :] + rng.normal(scale=0.8, size=(n_c, d))) * b_mult[None, :]
                + b_shift[None, :]
            )
            yb_list.append(np.full(n_c, 0 if ci == 0 else 1, dtype=int))
            cb_list.append(np.full(n_c, ci == 0, dtype=bool))
        X_parts.append(np.vstack(xb_list))
        b_parts.extend([f"batch_{b_idx}"] * (3 * n_c))
        y_parts.append(np.concatenate(yb_list))
        ctrl_parts.append(np.concatenate(cb_list))

    return (
        np.vstack(X_parts),
        np.array(b_parts, dtype=object),
        np.concatenate(y_parts),
        np.concatenate(ctrl_parts),
    )


def test_all_six_methods_remove_batch_effect_and_preserve_finiteness():
    X, batches, y, ctrl = _make_synthetic_batch_data(n_per_batch=60, d=32, seed=42)
    fit_mask = np.isin(batches, ["batch_0", "batch_1"])

    Z_raw = raw_zscore_correct(X, fit_mask=fit_mask)
    Z_mad = per_plate_mad_correct(X, batches=batches, ctrl_mask=ctrl, fit_mask=fit_mask)
    Z_zca = control_zca_cor_correct(X, batches=batches, ctrl_mask=ctrl, fit_mask=fit_mask, reg=0.1)
    Z_cb = combat_eb_correct(X, batches=batches)
    Z_hm = harmony_correct(X, batches=batches, n_pcs=20, seed=42)
    Z_zh = zca_cor_then_harmony_correct(
        X, batches=batches, ctrl_mask=ctrl, fit_mask=fit_mask, n_pcs=20, seed=42
    )

    for name, Z in [
        ("raw", Z_raw),
        ("mad", Z_mad),
        ("zca", Z_zca),
        ("combat", Z_cb),
        ("harmony", Z_hm),
        ("zca_harmony", Z_zh),
    ]:
        assert Z.shape[0] == len(X), name
        assert np.all(np.isfinite(Z)), name

    # Raw has severe batch separability on controls; every correction method must improve mixing!
    raw_probe = compute_batch_probe_auroc(Z_raw[ctrl], batches[ctrl], seed=42)
    mad_probe = compute_batch_probe_auroc(Z_mad[ctrl], batches[ctrl], seed=42)
    zca_probe = compute_batch_probe_auroc(Z_zca[ctrl], batches[ctrl], seed=42)
    # Exact plate centering (kappa=0) when batch controls are abundant removes additive shift completely
    Z_zca_exact = control_zca_cor_correct(
        X, batches=batches, ctrl_mask=ctrl, fit_mask=fit_mask, reg=0.1, kappa=0.0
    )
    zca_exact_probe = compute_batch_probe_auroc(Z_zca_exact[ctrl], batches[ctrl], seed=42)
    hm_probe = compute_batch_probe_auroc(Z_hm[ctrl], batches[ctrl], seed=42)
    cb_probe = compute_batch_probe_auroc(Z_cb[ctrl], batches[ctrl], seed=42)

    assert raw_probe > 0.95
    assert zca_probe < raw_probe - 0.10
    assert zca_exact_probe < 0.75
    assert mad_probe < 0.75
    assert hm_probe < raw_probe - 0.25
    assert cb_probe < raw_probe - 0.25

    Z_mad_zca = per_plate_mad_then_zca_cor_correct(
        X, batches=batches, ctrl_mask=ctrl, fit_mask=fit_mask, reg=0.1
    )
    Z_mad_zh = mad_zca_then_harmony_correct(
        X, batches=batches, ctrl_mask=ctrl, fit_mask=fit_mask, n_pcs=20, seed=42
    )
    assert Z_mad_zca.shape[0] == len(X) and np.all(np.isfinite(Z_mad_zca))
    assert Z_mad_zh.shape[0] == len(X) and np.all(np.isfinite(Z_mad_zh))
    assert compute_batch_probe_auroc(Z_mad_zca[ctrl], batches[ctrl], seed=42) < 0.75

    # Inductive per_plate_mad_then_zca_cor must also have exact 0.0 historical drift
    Z_mz_before = per_plate_mad_then_zca_cor_correct(
        X[fit_mask], batches[fit_mask], ctrl[fit_mask], reg=0.1
    )
    d_mz = compute_historical_drift(Z_mz_before, Z_mad_zca[fit_mask])
    assert d_mz["pairwise_sim_mae"] == 0.0 and d_mz["mean_cosine_drift"] == 0.0

    raw_ilisi = compute_batch_ilisi(Z_raw[ctrl], batches[ctrl], k=20, seed=42)["ilisi_norm"]
    hm_ilisi = compute_batch_ilisi(Z_hm[ctrl], batches[ctrl], k=20, seed=42)["ilisi_norm"]
    zca_ilisi = compute_batch_ilisi(Z_zca_exact[ctrl], batches[ctrl], k=20, seed=42)["ilisi_norm"]
    assert hm_ilisi > raw_ilisi + 0.3
    assert zca_ilisi > raw_ilisi + 0.3


def test_inductive_methods_have_strictly_zero_historical_drift_while_transductive_drift():
    X, batches, _, ctrl = _make_synthetic_batch_data(n_per_batch=60, d=32, seed=7)
    tr_mask = np.isin(batches, ["batch_0", "batch_1"])

    # Inductive control_zca_cor MUST produce bit-identical training embeddings when batch_2 arrives!
    Z_zca_before = control_zca_cor_correct(X[tr_mask], batches[tr_mask], ctrl[tr_mask], reg=0.1)
    Z_zca_after = control_zca_cor_correct(X, batches, ctrl, fit_mask=tr_mask, reg=0.1)[tr_mask]
    d_zca = compute_historical_drift(Z_zca_before, Z_zca_after)
    assert d_zca["pairwise_sim_mae"] == 0.0
    assert d_zca["mean_cosine_drift"] == 0.0
    assert d_zca["pairwise_sim_spearman"] == 1.0

    # Transductive Harmony refits across batches -> measurable non-zero cpdrift on historical rows!
    Z_hm_before = harmony_correct(X[tr_mask], batches[tr_mask], n_pcs=20, seed=7)
    Z_hm_after = harmony_correct(X, batches, n_pcs=20, seed=7)[tr_mask]
    d_hm = compute_historical_drift(Z_hm_before, Z_hm_after)
    assert d_hm["pairwise_sim_mae"] > 1e-4

    # Inductive train-only Harmony projection works cleanly without refitting on batch_2
    Z_tr, Z_te = harmony_train_only_project(
        X[tr_mask], batches[tr_mask], X[~tr_mask], n_pcs=20, seed=7
    )
    assert Z_tr.shape == (int(tr_mask.sum()), 20)
    assert Z_te.shape == (int((~tr_mask).sum()), 20)
    assert np.all(np.isfinite(Z_tr)) and np.all(np.isfinite(Z_te))


def test_thin_svd_zca_matches_full_eigendecomposition_for_wide_matrices():
    """Verify exact numerical equivalence between Woodbury thin-SVD ZCA and dense eigendecomposition."""
    rng = np.random.default_rng(123)
    n, d = 60, 1600  # d > 1500 triggers thin-SVD branch!
    X = rng.normal(size=(n, d))
    batches = np.array(["p1"] * 30 + ["p2"] * 30, dtype=object)
    ctrl = np.zeros(n, dtype=bool)
    ctrl[:15] = True
    ctrl[30:45] = True

    Z_thin = control_zca_cor_correct(X, batches, ctrl, reg=0.1, l2_norm=False)

    # Dense reference calculation
    C = X.copy()
    g_mu = np.median(C[ctrl], axis=0)
    for b in ("p1", "p2"):
        mb = batches == b
        mc = mb & ctrl
        w = mc.sum() / (mc.sum() + 2.0)
        C[mb] -= w * np.median(C[mc], axis=0) + (1.0 - w) * g_mu
    sd = np.std(C[ctrl], axis=0)
    Xs = np.clip(C / np.where(sd > 1e-8, sd, 1.0), -10.0, 10.0)
    Cc = Xs[ctrl] - Xs[ctrl].mean(axis=0, keepdims=True)
    cov = (Cc.T @ Cc) / (len(Cc) - 1)
    ev, V = np.linalg.eigh(cov)
    Z_dense = ((Xs @ V) / np.sqrt(np.maximum(ev, 0.0) + 0.1)) @ V.T

    max_diff = float(np.max(np.abs(Z_thin - Z_dense)))
    assert max_diff < 1e-10, f"Thin-SVD ZCA diverged from dense ZCA: max_diff={max_diff}"
