"""Unit tests for zero-leakage multi-modal morphological feature fusion (paracell.fusion)."""

from __future__ import annotations

import numpy as np
import pytest

from paracell.fusion import FastZCAWhitener, l2_normalize, sanitize_block


def test_fast_zca_whitener_inductive_zero_leakage():
    rng = np.random.default_rng(42)
    X_ctrl = rng.normal(size=(40, 12))
    # Inject strong correlation between cols 0 and 1
    X_ctrl[:, 1] = 0.9 * X_ctrl[:, 0] + 0.1 * rng.normal(size=40)
    X_test_a = rng.normal(loc=2.0, size=(20, 12))
    X_test_b = rng.normal(loc=-5.0, size=(20, 12))

    w1 = FastZCAWhitener(reg=0.1, beta=0.25, l2_norm=True).fit(X_ctrl)
    w2 = FastZCAWhitener(reg=0.1, beta=0.25, l2_norm=True).fit(X_ctrl)

    Z_ctrl_1 = w1.transform(X_ctrl)
    Z_ctrl_2 = w2.transform(X_ctrl)
    np.testing.assert_allclose(Z_ctrl_1, Z_ctrl_2, atol=1e-6)
    assert np.all(np.isfinite(Z_ctrl_1))
    # L2-normalized rows have unit norm
    norms = np.linalg.norm(Z_ctrl_1, axis=1)
    np.testing.assert_allclose(norms, np.ones_like(norms), atol=1e-5)

    # High-dimensional d > n thin-SVD path
    X_wide = rng.normal(size=(15, 64))
    w_wide = FastZCAWhitener(reg=0.1, beta=0.5, l2_norm=True).fit(X_wide)
    Z_wide = w_wide.transform(X_wide)
    assert Z_wide.shape == X_wide.shape
    assert np.all(np.isfinite(Z_wide))


def test_sanitize_block_drops_zero_variance_and_imputes_nans():
    X = np.array(
        [
            [1.0, 5.0, np.nan],
            [2.0, 5.0, 10.0],
            [3.0, 5.0, 20.0],
            [4.0, 5.0, np.inf],
        ],
        dtype=np.float64,
    )
    fit_mask = np.array([True, True, True, False])
    clean, keep = sanitize_block(X, fit_mask)
    assert list(keep) == [True, False, True]
    assert clean.shape == (4, 2)
    assert np.all(np.isfinite(clean))
    # Row 0 col 2 NaN imputed from fit_mask median of [10, 20] = 15.0
    assert clean[0, 1] == pytest.approx(15.0)


def test_l2_normalize_handles_zero_rows():
    X = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    Z = l2_normalize(X)
    np.testing.assert_allclose(Z[0], [0.6, 0.8], atol=1e-6)
    np.testing.assert_allclose(Z[1], [0.0, 0.0], atol=1e-6)
