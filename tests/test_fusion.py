"""Unit tests for zero-leakage multi-modal morphological feature fusion (paracell.fusion)."""

from __future__ import annotations

import numpy as np
import pytest

from paracell.fusion import (
    CompactPCA,
    FastZCAWhitener,
    choose_youden_threshold,
    compute_orthogonal_residual,
    compute_unsupervised_weights,
    fit_lopo_balanced_logreg,
    fit_lopo_balanced_svm,
    fit_lopo_mkl_block_ridge,
    fit_lopo_simplex_stack,
    fuse_early_weighted,
    fuse_joint_pca_zca,
    fuse_joint_zca,
    fuse_orthogonal_residual,
    fuse_rcca,
    fuse_similarity_rrf,
    fuse_similarity_zscore,
    l2_normalize,
    sanitize_block,
)


def _make_multimodal_synthetic(seed: int = 42):
    rng = np.random.default_rng(seed)
    n_ctrl, n_pert = 36, 48
    n = n_ctrl + n_pert
    ctrl_mask = np.zeros(n, dtype=bool)
    ctrl_mask[:n_ctrl] = True
    pert_mask = ~ctrl_mask

    # Shared biological signal + modality-specific signal
    y_bin = np.zeros(n, dtype=int)
    y_bin[n_ctrl + n_pert // 2 :] = 1
    z_shared = rng.normal(size=(n, 3))
    z_shared[y_bin == 1, 0] += 2.0

    X_deep = z_shared @ rng.normal(size=(3, 16)) + 0.5 * rng.normal(size=(n, 16))
    X_eng = z_shared @ rng.normal(size=(3, 12)) + 0.5 * rng.normal(size=(n, 12))
    X_eng[y_bin == 1, -2:] += 1.5  # unique classical signal
    plates = np.array([f"p{i % 3}" for i in range(n)])
    return X_deep, X_eng, ctrl_mask, pert_mask, y_bin, plates


def test_fast_zca_whitener_inductive_zero_leakage():
    rng = np.random.default_rng(42)
    X_ctrl = rng.normal(size=(40, 12))
    X_ctrl[:, 1] = 0.9 * X_ctrl[:, 0] + 0.1 * rng.normal(size=40)

    w1 = FastZCAWhitener(reg=0.1, beta=0.25, l2_norm=True).fit(X_ctrl)
    w2 = FastZCAWhitener(reg=0.1, beta=0.25, l2_norm=True).fit(X_ctrl)
    Z1, Z2 = w1.transform(X_ctrl), w2.transform(X_ctrl)
    np.testing.assert_allclose(Z1, Z2, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(Z1, axis=1), np.ones(len(X_ctrl)), atol=1e-5)

    # High-dimensional d > n thin-SVD path
    X_wide = rng.normal(size=(15, 64))
    w_wide = FastZCAWhitener(reg=0.1, beta=0.5, l2_norm=True).fit(X_wide)
    Z_wide = w_wide.transform(X_wide)
    assert Z_wide.shape == X_wide.shape
    assert np.all(np.isfinite(Z_wide))


def test_sanitize_block_and_l2_normalize():
    X = np.array(
        [[1.0, 5.0, np.nan], [2.0, 5.0, 10.0], [3.0, 5.0, 20.0], [4.0, 5.0, np.inf]],
        dtype=np.float64,
    )
    fit_mask = np.array([True, True, True, False])
    clean, keep = sanitize_block(X, fit_mask)
    assert list(keep) == [True, False, True]
    assert clean[0, 1] == pytest.approx(15.0)

    Z = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    np.testing.assert_allclose(Z[0], [0.6, 0.8], atol=1e-6)
    np.testing.assert_allclose(Z[1], [0.0, 0.0], atol=1e-6)


def test_compact_pca_and_unsupervised_fusion_operators():
    X_deep, X_eng, ctrl_mask, pert_mask, _, _ = _make_multimodal_synthetic()
    blocks = {"deep": l2_normalize(X_deep), "eng": l2_normalize(X_eng)}

    pca = CompactPCA(n_components=8).fit(blocks["deep"])
    Z_pca = pca.transform(blocks["deep"])
    assert Z_pca.shape == (len(X_deep), 8)
    assert np.all(np.isfinite(Z_pca))

    weights = compute_unsupervised_weights(blocks, ctrl_mask=ctrl_mask, pert_mask=pert_mask)
    assert "spectral_excess_lin" in weights and "snr_disp_lin" in weights
    assert pytest.approx(sum(weights["spectral_excess_lin"].values()), abs=1e-5) == 1.0

    Z_early = fuse_early_weighted(blocks, weights["snr_disp_lin"])
    assert Z_early.shape == (len(X_deep), 28)

    Z_jzca = fuse_joint_zca(blocks, fit_ctrl_mask=ctrl_mask, beta=0.25)
    assert Z_jzca.shape == (len(X_deep), 28)
    assert np.all(np.isfinite(Z_jzca))

    Z_jpca = fuse_joint_pca_zca(
        blocks,
        fit_ctrl_mask=ctrl_mask,
        fit_unlab_mask=np.ones(len(X_deep), dtype=bool),
        k_per_block=6,
    )
    assert Z_jpca.shape == (len(X_deep), 12)

    res = compute_orthogonal_residual(
        blocks["deep"],
        blocks["eng"],
        fit_mask=np.ones(len(X_deep), dtype=bool),
        fit_ctrl_mask=ctrl_mask,
    )
    assert res.shape == blocks["eng"].shape
    Z_orth = fuse_orthogonal_residual(
        blocks["deep"],
        [blocks["eng"]],
        fit_mask=np.ones(len(X_deep), dtype=bool),
        fit_ctrl_mask=ctrl_mask,
    )
    assert Z_orth.shape[0] == len(X_deep) and np.all(np.isfinite(Z_orth))

    Z_rcca = fuse_rcca(
        blocks["deep"],
        blocks["eng"],
        fit_mask=np.ones(len(X_deep), dtype=bool),
        fit_ctrl_mask=ctrl_mask,
        n_comp=4,
    )
    assert Z_rcca.shape[0] == len(X_deep) and np.all(np.isfinite(Z_rcca))


def test_similarity_fusion_zscore_and_rrf():
    X_deep, X_eng, _, _, _, _ = _make_multimodal_synthetic()
    S1 = l2_normalize(X_deep) @ l2_normalize(X_deep).T
    S2 = l2_normalize(X_eng) @ l2_normalize(X_eng).T
    S_z = fuse_similarity_zscore({"deep": S1, "eng": S2})
    S_rrf = fuse_similarity_rrf({"deep": S1, "eng": S2}, k0=30.0)
    assert S_z.shape == S1.shape and S_rrf.shape == S1.shape
    assert np.all(np.isfinite(S_z)) and np.all(np.isfinite(S_rrf))
    # Self-similarity on diagonal should dominate RRF
    assert float(np.mean(np.diag(S_rrf))) > float(np.mean(S_rrf))


def test_lopo_classifiers_stacking_and_mkl():
    X_deep, X_eng, _, pert_mask, y_bin, plates = _make_multimodal_synthetic()
    tr_X = X_deep[pert_mask]
    tr_y = y_bin[pert_mask]
    tr_p = plates[pert_mask]

    lr_clf, lr_c, lr_auc, lr_oof, lr_thr = fit_lopo_balanced_logreg(
        tr_X, tr_y, tr_p, c_grid=(0.1, 1.0)
    )
    svm_clf, svm_c, svm_auc, svm_oof, svm_thr = fit_lopo_balanced_svm(
        tr_X, tr_y, tr_p, c_grid=(0.1, 1.0)
    )
    assert lr_auc > 0.7 and svm_auc > 0.7
    assert np.isfinite(lr_thr) and np.isfinite(svm_thr)

    thr = choose_youden_threshold(tr_y, lr_oof)
    assert np.isfinite(thr)

    probs_stack, stack_w, stack_auc, _ = fit_lopo_simplex_stack(
        oof_scores={"deep": lr_oof, "eng": svm_oof},
        all_scores={"deep": lr_oof, "eng": svm_oof},
        y_train=tr_y,
        plates_train=tr_p,
    )
    assert stack_auc > 0.7 and len(probs_stack) == len(tr_y)

    probs_mkl, mkl_cfg, mkl_auc, _ = fit_lopo_mkl_block_ridge(
        Z_blocks={"deep": l2_normalize(X_deep), "eng": l2_normalize(X_eng)},
        tr_mask=pert_mask,
        y_train=tr_y,
        plates_train=tr_p,
        w_grid=(0.25, 0.5, 0.75),
        c_grid=(0.1, 1.0),
    )
    assert mkl_auc > 0.7 and len(probs_mkl) == len(X_deep)
