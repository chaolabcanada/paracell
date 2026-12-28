"""Zero-label batch correction methods and evaluation diagnostics for Paracell.

Provides an apples-to-apples suite of widely accepted image-based profiling and
single-cell batch correction algorithms (zero class / perturbation labels used):

Inductive methods (fit once on reference/training batches -> transform unseen plates
zero-shot with 0.0000 historical representation drift):
  * ``raw_zscore``: global feature standardization (no batch correction baseline)
  * ``per_plate_mad``: Broad Cell Painting per-plate control median / MAD scaling
  * ``control_zca_cor``: Paracell default empirical-Bayes plate-control centering
    (kappa=2) + global control variance scaling + regularized ZCA-cor sphering

Transductive methods (require joint batch pool at correction time, zero class labels):
  * ``combat_eb``: parametric empirical-Bayes ComBat (Johnson, Li & Rabinovic, 2007)
  * ``harmony``: official Harmony soft-clustering mixture regression (Korsunsky et al.,
    Nature Methods 2019; Arevalo et al., Nature Communications 2024 JUMP-CP settings)
  * ``zca_cor_then_harmony``: control-fitted ZCA-cor sphering followed by Harmony

Also provides ``harmony_train_only`` (inductive query projection onto training Harmony
PCA basis without refitting) and Arévalo et al. (2024) / cpdrift (2026) diagnostics:
  * ``compute_batch_ilisi`` (normalized kNN batch-mixing inverse Simpson index on controls)
  * ``compute_batch_probe_auroc`` (5-fold CV batch predictability on controls; 0.50 = ideal)
  * ``compute_historical_drift`` (representation & similarity rank shift when new batches arrive)

References
----------

* Kessy, A., Lewin, A., & Strimmer, K. (2018). Optimal whitening and decorrelation.
  *The American Statistician*, 72(4), 309-314.
  https://doi.org/10.1080/00031305.2016.1277159
* Chen, Y., Wiesel, A., Eldar, Y. C., & Hero, A. O. (2010). Shrinkage algorithms for
  MMSE covariance estimation. *IEEE Transactions on Signal Processing*, 58(10),
  5016-5029. https://doi.org/10.1109/TSP.2010.2053029
* Arevalo, J., Su, E., Ewald, J. D., et al. (2024). Evaluating batch correction methods
  for image-based cell profiling. *Nature Communications*, 15, 6516.
  https://doi.org/10.1038/s41467-024-50613-5
* Korsunsky, I., Millard, N., Fan, J., et al. (2019). Fast, sensitive and accurate
  integration of single-cell data with Harmony. *Nature Methods*, 16(12), 1289-1296.
  https://doi.org/10.1038/s41592-019-0619-0
"""

from __future__ import annotations

from typing import Dict, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold


def oas_correlation_shrinkage(eigvals: np.ndarray, n0: int, p: int) -> float:
    """Exact Chen et al. (IEEE TSP 2010) OAS analytical shrinkage for correlation R_0.

    Computes optimal shrinkage ``lam`` in ``R_lam = (1 - lam) R_0 + lam I_p`` directly from
    sample eigenvalues without materializing a ``p x p`` matrix. Automatically increases
    shrinkage when ``p >= n0`` to prevent Marchenko-Pastur trailing-eigenvalue amplification.
    """
    ev = np.maximum(np.asarray(eigvals, dtype=np.float64), 0.0)
    tr_r = float(np.sum(ev))
    tr_r2 = float(np.sum(ev**2))
    p_f = float(max(p, 2))
    n_f = float(max(n0, 2))
    num = (1.0 - 2.0 / p_f) * tr_r2 + (tr_r**2)
    denom = (n_f + 1.0 - 2.0 / p_f) * max(tr_r2 - (tr_r**2) / p_f, 1e-8)
    return float(np.clip(num / denom, 0.01, 0.98))


def _whiten_block_from_controls(
    Xs: np.ndarray,
    fit_ctrl: np.ndarray,
    reg: Union[float, Literal["oas"]] = 0.1,
    shrinkage_mode: Literal["additive", "convex"] = "additive",
    unit_ctrl_std: bool = False,
    valid_cols: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Fit exact regularized ZCA-cor whitening on ``Xs[fit_ctrl]`` and apply to ``Xs``.

    ``shrinkage_mode="additive"`` (Paracell default) applies ``(R + reg * I)^{-1/2}``.
    ``shrinkage_mode="convex"`` (or ``reg="oas"``) applies ``((1 - lam) R + lam * I)^{-1/2}``.
    """
    C_ctrl = Xs[fit_ctrl]
    C_ctrl = C_ctrl - C_ctrl.mean(axis=0, keepdims=True)
    n_ctrl, d = C_ctrl.shape
    use_oas = isinstance(reg, str) and reg.lower() == "oas"
    if isinstance(reg, str) and not use_oas:
        raise ValueError(f"Unsupported reg={reg!r}; expected float or 'oas'.")
    if shrinkage_mode not in ("additive", "convex"):
        raise ValueError(f"shrinkage_mode must be 'additive' or 'convex'; got {shrinkage_mode!r}")

    p_eff = int(valid_cols.sum()) if valid_cols is not None else d
    use_convex = use_oas or (shrinkage_mode == "convex")

    if d <= n_ctrl or d <= 1500:
        cov = (C_ctrl.T @ C_ctrl) / max(n_ctrl - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        if use_oas:
            lam = oas_correlation_shrinkage(eigvals, n0=n_ctrl, p=p_eff)
        else:
            lam = float(np.clip(float(reg), 1e-6, 0.9999)) if use_convex else float(reg)
        denom = ((1.0 - lam) * eigvals + lam) if use_convex else (eigvals + lam)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(denom, 1e-12))
        Z = ((Xs @ eigvecs) * inv_sqrt[None, :]) @ eigvecs.T
        Z0 = ((Xs[fit_ctrl] @ eigvecs) * inv_sqrt[None, :]) @ eigvecs.T if unit_ctrl_std else None
    else:
        _, S, Vt = np.linalg.svd(C_ctrl, full_matrices=False)
        eigvals = (S**2) / max(n_ctrl - 1, 1)
        if use_oas:
            lam = oas_correlation_shrinkage(eigvals, n0=n_ctrl, p=p_eff)
        else:
            lam = float(np.clip(float(reg), 1e-6, 0.9999)) if use_convex else float(reg)
        base = 1.0 / np.sqrt(max(lam, 1e-12))
        denom = ((1.0 - lam) * eigvals + lam) if use_convex else (eigvals + lam)
        delta = (1.0 / np.sqrt(np.maximum(denom, 1e-12))) - base
        proj = Xs @ Vt.T
        Z = base * Xs + (proj * delta[None, :]) @ Vt
        if unit_ctrl_std:
            proj0 = Xs[fit_ctrl] @ Vt.T
            Z0 = base * Xs[fit_ctrl] + (proj0 * delta[None, :]) @ Vt
        else:
            Z0 = None

    if unit_ctrl_std and Z0 is not None:
        w_sd = Z0.std(axis=0)
        w_sd = np.where(w_sd > 1e-6, w_sd, 1.0)
        Z = Z / w_sd[None, :]
        if valid_cols is not None:
            Z[:, ~valid_cols] = 0.0

    return Z, float(lam)


def _apply_grouped_or_global_zca(
    Xs: np.ndarray,
    fit_ctrl: np.ndarray,
    reg: Union[float, Literal["oas"]] = 0.1,
    shrinkage_mode: Literal["additive", "convex"] = "additive",
    groups: Optional[Sequence[object]] = None,
    min_group_ctrls: int = 10,
    unit_ctrl_std: bool = False,
) -> np.ndarray:
    if groups is None:
        Z, _ = _whiten_block_from_controls(
            Xs,
            fit_ctrl=fit_ctrl,
            reg=reg,
            shrinkage_mode=shrinkage_mode,
            unit_ctrl_std=unit_ctrl_std,
        )
        return Z

    g_arr = np.asarray(groups, dtype=object)
    if len(g_arr) != len(Xs):
        raise ValueError(f"groups length ({len(g_arr)}) must match X rows ({len(Xs)}).")
    Z = np.empty_like(Xs, dtype=np.float64)
    for g in pd.unique(g_arr):
        mg = g_arr == g
        g_ctrl = mg & fit_ctrl
        if int(g_ctrl.sum()) >= int(min_group_ctrls):
            Zg, _ = _whiten_block_from_controls(
                Xs[mg],
                fit_ctrl=fit_ctrl[mg],
                reg=reg,
                shrinkage_mode=shrinkage_mode,
                unit_ctrl_std=unit_ctrl_std,
            )
            Z[mg] = Zg
        else:
            # Inductive fallback to global fit_ctrl when group controls are sparse
            Z_glob, _ = _whiten_block_from_controls(
                Xs,
                fit_ctrl=fit_ctrl,
                reg=reg,
                shrinkage_mode=shrinkage_mode,
                unit_ctrl_std=unit_ctrl_std,
            )
            Z[mg] = Z_glob[mg]
    return Z


def l2_normalize_rows(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


def _sanitize_and_select_columns(
    X: np.ndarray,
    fit_mask: np.ndarray,
    max_nan_frac: float = 0.30,
    min_std: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Impute non-finite entries using fit_mask medians and drop dead columns."""
    arr = np.asarray(X, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    fit_m = np.asarray(fit_mask, dtype=bool)
    if not fit_m.any():
        fit_m = np.ones(len(arr), dtype=bool)

    nan_frac = np.isnan(arr[fit_m]).mean(axis=0)
    keep1 = nan_frac <= max_nan_frac
    if not keep1.any():
        keep1 = np.ones(arr.shape[1], dtype=bool)
    arr = arr[:, keep1]

    med = np.nanmedian(arr[fit_m], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        arr = np.where(nan_mask, med[None, :], arr)

    sd = np.std(arr[fit_m], axis=0)
    keep2 = np.isfinite(sd) & (sd > min_std)
    if not keep2.any():
        keep2 = np.ones(arr.shape[1], dtype=bool)
    arr = arr[:, keep2]

    kept_idx = np.flatnonzero(keep1)[keep2]
    return arr, kept_idx, med[keep2]


def raw_zscore_correct(
    X: np.ndarray,
    fit_mask: Optional[np.ndarray] = None,
    clip: float = 10.0,
    l2_norm: bool = True,
) -> np.ndarray:
    """Global standardization fitted strictly on ``fit_mask`` (zero batch correction)."""
    n = len(X)
    fit_m = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    arr, _, _ = _sanitize_and_select_columns(X, fit_m)
    mu = np.mean(arr[fit_m], axis=0)
    sd = np.std(arr[fit_m], axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Z = np.clip((arr - mu[None, :]) / sd[None, :], -clip, clip)
    return l2_normalize_rows(Z) if l2_norm else Z


def per_plate_mad_correct(
    X: np.ndarray,
    batches: Sequence[object],
    ctrl_mask: np.ndarray,
    fit_mask: Optional[np.ndarray] = None,
    min_plate_ctrls: int = 5,
    kappa: float = 0.0,
    clip: float = 10.0,
    l2_norm: bool = True,
    preserve_columns: bool = False,
) -> np.ndarray:
    """Inductive per-plate control median/MAD scaling (Broad Cell Painting standard).

    Global fallback median and MAD are estimated strictly on ``fit_mask & ctrl_mask``
    so unseen plates are normalized independently with 0.0000 historical drift.
    When ``preserve_columns=True``, retains exact input column count/order (zero-variance
    columns are centered to 0.0 rather than dropped) for DataFrame alignment.
    """
    n = len(X)
    b_arr = np.asarray(batches, dtype=object)
    c_mask = np.asarray(ctrl_mask, dtype=bool)
    fit_m = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    fit_ctrl = fit_m & c_mask
    if fit_ctrl.sum() < 2:
        fit_ctrl = fit_m

    if preserve_columns:
        arr = np.asarray(X, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        with np.errstate(all="ignore"):
            g_med = np.nanmedian(arr[fit_ctrl], axis=0)
            g_mad = np.nanmedian(np.abs(arr[fit_ctrl] - g_med[None, :]), axis=0) * 1.4826
            g_std = np.nanstd(arr[fit_ctrl], axis=0)
        g_med = np.where(np.isfinite(g_med), g_med, 0.0)
        g_scale = np.where(
            np.isfinite(g_mad) & (g_mad > 1e-6),
            g_mad,
            np.where(np.isfinite(g_std) & (g_std > 1e-6), g_std, 1.0),
        )
    else:
        arr, _, _ = _sanitize_and_select_columns(X, fit_ctrl)
        g_med = np.median(arr[fit_ctrl], axis=0)
        g_mad = np.median(np.abs(arr[fit_ctrl] - g_med[None, :]), axis=0) * 1.4826
        g_std = np.std(arr[fit_ctrl], axis=0)
        g_scale = np.where(g_mad > 1e-6, g_mad, np.where(g_std > 1e-6, g_std, 1.0))

    Z = np.empty_like(arr)
    for b in pd.unique(b_arr):
        mb = b_arr == b
        mc = mb & c_mask
        n_c = int(mc.sum())
        if n_c >= 1:
            with np.errstate(all="ignore"):
                p_med = (
                    np.nanmedian(arr[mc], axis=0)
                    if preserve_columns
                    else np.median(arr[mc], axis=0)
                )
            if preserve_columns:
                p_med = np.where(np.isfinite(p_med), p_med, g_med)
            w = n_c / (n_c + kappa)
            med = w * p_med + (1.0 - w) * g_med
        else:
            med = g_med
        if n_c >= min_plate_ctrls:
            with np.errstate(all="ignore"):
                p_mad = (
                    np.nanmedian(np.abs(arr[mc] - p_med[None, :]), axis=0) * 1.4826
                    if preserve_columns
                    else np.median(np.abs(arr[mc] - p_med[None, :]), axis=0) * 1.4826
                )
            scale = np.where(np.isfinite(p_mad) & (p_mad > 1e-6), p_mad, g_scale)
        else:
            scale = g_scale
        z_blk = (arr[mb] - med[None, :]) / scale[None, :]
        Z[mb] = np.where(np.isfinite(z_blk), np.clip(z_blk, -clip, clip), 0.0)

    return l2_normalize_rows(Z) if l2_norm else Z


def control_zca_cor_correct(
    X: np.ndarray,
    batches: Sequence[object],
    ctrl_mask: np.ndarray,
    fit_mask: Optional[np.ndarray] = None,
    cov_ctrl_mask: Optional[np.ndarray] = None,
    reg: Union[float, Literal["oas"]] = 0.1,
    kappa: float = 2.0,
    clip: float = 10.0,
    l2_norm: bool = True,
    shrinkage_mode: Literal["additive", "convex"] = "additive",
    groups: Optional[Sequence[object]] = None,
    min_group_ctrls: int = 10,
    unit_ctrl_std: bool = False,
) -> np.ndarray:
    """Inductive Paracell default: EB plate-control centering + control-fitted ZCA-cor sphering.

    Fits global control center, feature scaling, and whitening matrix strictly on
    ``fit_mask & (cov_ctrl_mask or ctrl_mask)``; unseen plates are centered independently on
    their own internal ``ctrl_mask`` (shrunk via ``kappa``) and projected zero-shot with 0.0000 drift.

    Supports fixed regularization (``reg=0.1``) or exact Chen et al. (2010;
    https://doi.org/10.1109/TSP.2010.2053029) analytical OAS optimal shrinkage
    (``reg="oas"``), optional convex correlation shrinkage (``shrinkage_mode="convex"``),
    ZCA-cor sphering (Kessy et al., 2018; https://doi.org/10.1080/00031305.2016.1277159),
    and optional per-group/microscope control whitening (``groups=...``). All defaults
    preserve exact Paracell v0.3.0 behavior.
    """
    n = len(X)
    b_arr = np.asarray(batches, dtype=object)
    c_mask = np.asarray(ctrl_mask, dtype=bool)
    cov_c = c_mask if cov_ctrl_mask is None else np.asarray(cov_ctrl_mask, dtype=bool)
    fit_m = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    fit_ctrl = fit_m & cov_c
    if fit_ctrl.sum() < 2:
        fit_ctrl = fit_m & c_mask
    if fit_ctrl.sum() < 2:
        fit_ctrl = fit_m

    arr, _, _ = _sanitize_and_select_columns(X, fit_ctrl)
    global_mu = np.median(arr[fit_ctrl], axis=0)

    Xc = np.empty_like(arr)
    for b in pd.unique(b_arr):
        mb = b_arr == b
        mc = mb & c_mask
        n_c = int(mc.sum())
        if n_c >= 1:
            w = n_c / (n_c + kappa)
            ctr = w * np.median(arr[mc], axis=0) + (1.0 - w) * global_mu
        else:
            ctr = global_mu
        Xc[mb] = arr[mb] - ctr[None, :]

    sd = np.std(Xc[fit_ctrl], axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xs = np.clip(Xc / sd[None, :], -clip, clip)

    Z = _apply_grouped_or_global_zca(
        Xs,
        fit_ctrl=fit_ctrl,
        reg=reg,
        shrinkage_mode=shrinkage_mode,
        groups=groups,
        min_group_ctrls=min_group_ctrls,
        unit_ctrl_std=unit_ctrl_std,
    )

    return l2_normalize_rows(Z) if l2_norm else Z


def per_plate_mad_then_zca_cor_correct(
    X: np.ndarray,
    batches: Sequence[object],
    ctrl_mask: np.ndarray,
    fit_mask: Optional[np.ndarray] = None,
    cov_ctrl_mask: Optional[np.ndarray] = None,
    min_plate_ctrls: int = 5,
    reg: Union[float, Literal["oas"]] = 0.1,
    kappa: float = 2.0,
    clip: float = 10.0,
    l2_norm: bool = True,
    shrinkage_mode: Literal["additive", "convex"] = "additive",
    groups: Optional[Sequence[object]] = None,
    min_group_ctrls: int = 10,
    unit_ctrl_std: bool = False,
) -> np.ndarray:
    """Unified strictly inductive zero-drift pipeline: Per-Plate WT MAD -> Control ZCA-cor.

    1. Independently normalizes each plate's additive offset AND multiplicative exposure/gain
       shift using that plate's internal controls (exact median/MAD when ``n_c >= min_plate_ctrls``,
       shrinking gracefully to global training control statistics via ``kappa`` when sparse).
    2. Applies regularized ZCA-cor covariance whitening fitted strictly on ``fit_mask & cov_ctrl_mask``
       (globally or per ``groups``, with fixed ``reg`` or analytical ``reg="oas"``)
       to decorrelate redundant morphology/deep dimensions with 0.0000 historical drift.
    """
    n = len(X)
    b_arr = np.asarray(batches, dtype=object)
    c_mask = np.asarray(ctrl_mask, dtype=bool)
    cov_c = c_mask if cov_ctrl_mask is None else np.asarray(cov_ctrl_mask, dtype=bool)
    fit_m = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    fit_ctrl = fit_m & cov_c
    if fit_ctrl.sum() < 2:
        fit_ctrl = fit_m & c_mask
    if fit_ctrl.sum() < 2:
        fit_ctrl = fit_m

    arr, _, _ = _sanitize_and_select_columns(X, fit_ctrl)
    g_med = np.median(arr[fit_ctrl], axis=0)
    g_mad = np.median(np.abs(arr[fit_ctrl] - g_med[None, :]), axis=0) * 1.4826
    g_std = np.std(arr[fit_ctrl], axis=0)
    g_scale = np.where(g_mad > 1e-6, g_mad, np.where(g_std > 1e-6, g_std, 1.0))

    Xs = np.empty_like(arr)
    for b in pd.unique(b_arr):
        mb = b_arr == b
        mc = mb & c_mask
        n_c = int(mc.sum())
        if n_c >= min_plate_ctrls:
            med = np.median(arr[mc], axis=0)
            p_mad = np.median(np.abs(arr[mc] - med[None, :]), axis=0) * 1.4826
            scale = np.where(p_mad > 1e-6, p_mad, g_scale)
        elif n_c >= 1:
            p_med = np.median(arr[mc], axis=0)
            w = n_c / (n_c + kappa)
            med = w * p_med + (1.0 - w) * g_med
            scale = g_scale
        else:
            med = g_med
            scale = g_scale
        Xs[mb] = np.clip((arr[mb] - med[None, :]) / scale[None, :], -clip, clip)

    Z = _apply_grouped_or_global_zca(
        Xs,
        fit_ctrl=fit_ctrl,
        reg=reg,
        shrinkage_mode=shrinkage_mode,
        groups=groups,
        min_group_ctrls=min_group_ctrls,
        unit_ctrl_std=unit_ctrl_std,
    )

    return l2_normalize_rows(Z) if l2_norm else Z


def zca_cor_whiten_pre_normalized(
    X: np.ndarray,
    ctrl_mask: np.ndarray,
    fit_mask: Optional[np.ndarray] = None,
    reg: Union[float, Literal["oas"]] = 0.05,
    groups: Optional[Sequence[object]] = None,
    min_group_ctrls: int = 10,
    shrinkage_mode: Literal["additive", "convex"] = "convex",
    unit_ctrl_std: bool = True,
    clip: float = 15.0,
    l2_norm: bool = False,
    return_lambda: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, float]]]:
    """Apply inductive control-fitted ZCA-cor / OAS whitening to already plate-normalized features.

    Preserves exact column count and order (zero-variance control columns are zeroed rather
    than dropped), matching TVN sphering on pre-standardized Cell Painting / brightfield tables.
    """
    Xa = np.asarray(X, dtype=np.float64)
    Xa = np.where(np.isfinite(Xa), Xa, 0.0)
    n = len(Xa)
    c_mask = np.asarray(ctrl_mask, dtype=bool)
    fit_m = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    fit_ctrl = fit_m & c_mask

    def _run_block(X_blk: np.ndarray, m_ctrl: np.ndarray) -> Tuple[np.ndarray, float]:
        n0 = int(m_ctrl.sum())
        if n0 < 5:
            return np.clip(X_blk, -clip, clip).astype(np.float32), 1.0
        X0 = X_blk[m_ctrl]
        mu = X0.mean(axis=0)
        sd = X0.std(axis=0)
        valid_sd = sd > 1e-6
        sd_safe = np.where(valid_sd, sd, 1.0)
        Xs_blk = (X_blk - mu[None, :]) / sd_safe[None, :]
        Xs_blk[:, ~valid_sd] = 0.0
        Z_blk, lam_u = _whiten_block_from_controls(
            Xs_blk,
            fit_ctrl=m_ctrl,
            reg=reg,
            shrinkage_mode=shrinkage_mode,
            unit_ctrl_std=unit_ctrl_std,
            valid_cols=valid_sd,
        )
        Z_blk = np.where(np.isfinite(Z_blk), np.clip(Z_blk, -clip, clip), 0.0)
        return Z_blk.astype(np.float32), lam_u

    lam_info: Dict[str, float] = {}
    if groups is None:
        Z, lam_u = _run_block(Xa, fit_ctrl)
        lam_info["global"] = round(float(lam_u), 4)
    else:
        g_arr = np.asarray(groups, dtype=object)
        if len(g_arr) != n:
            raise ValueError(f"groups length ({len(g_arr)}) must match X rows ({n}).")
        Z = np.empty_like(Xa, dtype=np.float32)
        global_cache: Optional[Tuple[np.ndarray, float]] = None
        for g in pd.unique(g_arr):
            mg = g_arr == g
            g_ctrl = mg & fit_ctrl
            if int(g_ctrl.sum()) >= int(min_group_ctrls):
                Zg, lam_u = _run_block(Xa[mg], fit_ctrl[mg])
                Z[mg] = Zg
                lam_info[str(g)] = round(float(lam_u), 4)
            else:
                if global_cache is None:
                    global_cache = _run_block(Xa, fit_ctrl)
                Z[mg] = global_cache[0][mg]
                lam_info[str(g)] = round(float(global_cache[1]), 4)

    if l2_norm:
        Z = l2_normalize_rows(Z).astype(np.float32)
    return (Z, lam_info) if return_lambda else Z


def _it_sol_combat(
    sdat: np.ndarray,
    g_hat: np.ndarray,
    d_hat: np.ndarray,
    g_bar: float,
    t2: float,
    a: float,
    b: float,
    conv: float = 1e-4,
    max_iter: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact empirical-Bayes iterative posterior solver for parametric ComBat."""
    n = np.sum(~np.isnan(sdat), axis=1).astype(np.float64)
    g_old = g_hat.copy()
    d_old = np.maximum(d_hat.copy(), 1e-6)
    for _ in range(max_iter):
        g_new = (t2 * n * g_hat + d_old * g_bar) / np.maximum(t2 * n + d_old, 1e-12)
        resid_sq = np.nansum((sdat - g_new[:, None]) ** 2, axis=1)
        d_new = (0.5 * resid_sq + b) / np.maximum(0.5 * n + a - 1.0, 1e-6)
        d_new = np.maximum(d_new, 1e-6)
        change = max(
            float(np.max(np.abs(g_new - g_old) / np.maximum(np.abs(g_old), 1e-6))),
            float(np.max(np.abs(d_new - d_old) / np.maximum(np.abs(d_old), 1e-6))),
        )
        g_old, d_old = g_new, d_new
        if change < conv:
            break
    return g_old, d_old


def combat_eb_correct(
    X: np.ndarray,
    batches: Sequence[object],
    clip: float = 10.0,
    l2_norm: bool = True,
) -> np.ndarray:
    """Parametric Empirical-Bayes ComBat (Johnson, Li & Rabinovic, Biostatistics 2007).

    Strictly unsupervised over unlabeled batch IDs (zero class/perturbation labels).
    Transductive: fits additive location and multiplicative scale shrinkage across
    all batches present in ``X``.
    """
    n = len(X)
    b_arr = np.asarray(batches, dtype=object)
    arr, _, _ = _sanitize_and_select_columns(X, np.ones(n, dtype=bool))
    uniq_b = pd.unique(b_arr)
    if len(uniq_b) <= 1:
        mu = arr.mean(axis=0, keepdims=True)
        sd = np.where(arr.std(axis=0, keepdims=True) > 1e-8, arr.std(axis=0, keepdims=True), 1.0)
        Z = np.clip((arr - mu) / sd, -clip, clip)
        return l2_normalize_rows(Z) if l2_norm else Z

    # Transpose to (G features, N samples) following Johnson et al. notation
    dat = arr.T
    # Pooled within-batch residual variance estimate (intercept-only design, zero class labels)
    b_indices = [np.flatnonzero(b_arr == b) for b in uniq_b]
    b_hats = np.zeros((dat.shape[0], len(uniq_b)), dtype=np.float64)
    for bi, idx in enumerate(b_indices):
        b_hats[:, bi] = dat[:, idx].mean(axis=1)
    # Grand mean weighted by batch sizes
    ns = np.array([len(idx) for idx in b_indices], dtype=np.float64)
    grand_mean = (b_hats @ ns) / max(ns.sum(), 1.0)

    resid_all = np.empty_like(dat)
    for bi, idx in enumerate(b_indices):
        resid_all[:, idx] = dat[:, idx] - b_hats[:, bi : bi + 1]
    var_pooled = np.mean(resid_all**2, axis=1)
    sd_pooled = np.sqrt(np.maximum(var_pooled, 1e-8))

    s_data = (dat - grand_mean[:, None]) / sd_pooled[:, None]
    s_data = np.clip(s_data, -20.0, 20.0)

    # Empirical batch location (gamma_hat) & scale (delta_hat)
    gamma_hat = np.zeros((dat.shape[0], len(uniq_b)), dtype=np.float64)
    delta_hat = np.ones((dat.shape[0], len(uniq_b)), dtype=np.float64)
    for bi, idx in enumerate(b_indices):
        gamma_hat[:, bi] = s_data[:, idx].mean(axis=1)
        if len(idx) >= 2:
            v = np.var(s_data[:, idx], axis=1, ddof=1)
            delta_hat[:, bi] = np.where(v > 1e-6, v, 1.0)

    # Empirical-Bayes hyperparameters per batch
    gamma_star = np.zeros_like(gamma_hat)
    delta_star = np.ones_like(delta_hat)
    for bi, idx in enumerate(b_indices):
        if len(idx) < 2:
            gamma_star[:, bi] = gamma_hat[:, bi]
            delta_star[:, bi] = 1.0
            continue
        g_bar = float(np.mean(gamma_hat[:, bi]))
        t2 = max(float(np.var(gamma_hat[:, bi], ddof=1)), 1e-6)
        m = float(np.mean(delta_hat[:, bi]))
        s2 = max(float(np.var(delta_hat[:, bi], ddof=1)), 1e-6)
        a_prior = (2.0 * s2 + m * m) / s2
        b_prior = (m * s2 + m**3) / s2
        g_s, d_s = _it_sol_combat(
            s_data[:, idx],
            gamma_hat[:, bi],
            delta_hat[:, bi],
            g_bar=g_bar,
            t2=t2,
            a=a_prior,
            b=b_prior,
        )
        gamma_star[:, bi] = g_s
        delta_star[:, bi] = d_s

    # Adjust standardized data and restore scale
    bayes_data = np.empty_like(s_data)
    for bi, idx in enumerate(b_indices):
        bayes_data[:, idx] = (s_data[:, idx] - gamma_star[:, bi : bi + 1]) / np.sqrt(
            np.maximum(delta_star[:, bi : bi + 1], 1e-6)
        )

    Z = np.clip(bayes_data.T, -clip, clip)
    return l2_normalize_rows(Z) if l2_norm else Z


def _run_harmony_on_pcs(
    Z_pca: np.ndarray,
    batches: Sequence[object],
    theta: float = 2.0,
    sigma: float = 0.1,
    lamb: Optional[float] = None,
    max_iter_harmony: int = 20,
    seed: int = 42,
    ncores: int = 4,
) -> np.ndarray:
    """Invoke official ``harmonypy.run_harmony`` safely across small and large N."""
    import harmonypy as hm

    n = len(Z_pca)
    b_str = [str(b) for b in batches]
    if len(set(b_str)) <= 1 or n < 6:
        return Z_pca.copy()

    # Official harmonypy / R harmony2 cluster heuristic: min(round(N/30), 100), floored at 2
    nclust = int(min(100, max(2, round(n / 30.0))))
    nclust = min(nclust, max(2, n // 4))
    meta_df = pd.DataFrame({"batch": b_str})
    ho = hm.run_harmony(
        np.ascontiguousarray(Z_pca, dtype=np.float64),
        meta_df,
        vars_use=["batch"],
        theta=float(theta),
        sigma=float(sigma),
        lamb=None if lamb is None else float(lamb),
        nclust=nclust,
        max_iter_harmony=int(max_iter_harmony),
        random_state=int(seed),
        ncores=int(ncores),
        verbose=False,
    )
    Z_corr = np.asarray(ho.Z_corr, dtype=np.float64)
    # Handle both harmonypy 2.x (N, D) and harmonypy 0.0.x (D, N)
    if Z_corr.shape[0] != n and Z_corr.shape[1] == n:
        Z_corr = Z_corr.T
    return Z_corr


def harmony_correct(
    X: np.ndarray,
    batches: Sequence[object],
    n_pcs: int = 100,
    theta: float = 2.0,
    sigma: float = 0.1,
    lamb: Optional[float] = None,
    max_iter_harmony: int = 20,
    seed: int = 42,
    pre_standardized: bool = False,
    l2_norm: bool = True,
) -> np.ndarray:
    """Official Harmony batch integration (Korsunsky et al., Nature Methods 2019).

    Standardizes features (unless ``pre_standardized=True``), computes exact PCA
    (up to ``n_pcs`` components, matching Arévalo et al. 2024 JUMP-CP protocol),
    and runs official ``harmonypy.run_harmony`` on unlabeled batch IDs.
    """
    n = len(X)
    if pre_standardized:
        Xs = np.asarray(X, dtype=np.float64)
    else:
        arr, _, _ = _sanitize_and_select_columns(X, np.ones(n, dtype=bool))
        mu = arr.mean(axis=0, keepdims=True)
        sd = arr.std(axis=0, keepdims=True)
        sd = np.where(sd > 1e-8, sd, 1.0)
        Xs = np.clip((arr - mu) / sd, -10.0, 10.0)

    k = int(min(n_pcs, Xs.shape[0] - 1, Xs.shape[1]))
    k = max(1, k)
    pca = PCA(
        n_components=k,
        svd_solver="randomized" if min(Xs.shape) > 500 else "full",
        random_state=seed,
    )
    Z_pca = pca.fit_transform(Xs)
    Z_corr = _run_harmony_on_pcs(
        Z_pca,
        batches=batches,
        theta=theta,
        sigma=sigma,
        lamb=lamb,
        max_iter_harmony=max_iter_harmony,
        seed=seed,
    )
    return l2_normalize_rows(Z_corr) if l2_norm else Z_corr


def harmony_train_only_project(
    X_tr: np.ndarray,
    batches_tr: Sequence[object],
    X_te: np.ndarray,
    n_pcs: int = 100,
    theta: float = 2.0,
    sigma: float = 0.1,
    lamb: Optional[float] = None,
    max_iter_harmony: int = 20,
    seed: int = 42,
    l2_norm: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inductive query test of Harmony: fit PCA + Harmony strictly on training batches,
    then project unseen test plates into the frozen training PCA basis without refitting."""
    X_all = np.vstack([X_tr, X_te])
    fit_m = np.zeros(len(X_all), dtype=bool)
    fit_m[: len(X_tr)] = True
    arr, _, _ = _sanitize_and_select_columns(X_all, fit_m)
    mu = arr[fit_m].mean(axis=0, keepdims=True)
    sd = arr[fit_m].std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xs_tr = np.clip((arr[: len(X_tr)] - mu) / sd, -10.0, 10.0)
    Xs_te = np.clip((arr[len(X_tr) :] - mu) / sd, -10.0, 10.0)

    k = int(max(1, min(n_pcs, Xs_tr.shape[0] - 1, Xs_tr.shape[1])))
    pca = PCA(
        n_components=k,
        svd_solver="randomized" if min(Xs_tr.shape) > 500 else "full",
        random_state=seed,
    )
    Z_tr_pca = pca.fit_transform(Xs_tr)
    Z_te_pca = pca.transform(Xs_te)
    Z_tr_corr = _run_harmony_on_pcs(
        Z_tr_pca,
        batches=batches_tr,
        theta=theta,
        sigma=sigma,
        lamb=lamb,
        max_iter_harmony=max_iter_harmony,
        seed=seed,
    )
    if l2_norm:
        return l2_normalize_rows(Z_tr_corr), l2_normalize_rows(Z_te_pca)
    return Z_tr_corr, Z_te_pca


def zca_cor_then_harmony_correct(
    X: np.ndarray,
    batches: Sequence[object],
    ctrl_mask: np.ndarray,
    fit_mask: Optional[np.ndarray] = None,
    cov_ctrl_mask: Optional[np.ndarray] = None,
    reg: float = 0.1,
    kappa: float = 2.0,
    n_pcs: int = 100,
    theta: float = 2.0,
    sigma: float = 0.1,
    lamb: Optional[float] = None,
    max_iter_harmony: int = 20,
    seed: int = 42,
    l2_norm: bool = True,
) -> np.ndarray:
    """Hybrid pipeline: control-fitted ZCA-cor sphering followed by Harmony alignment."""
    Z_zca = control_zca_cor_correct(
        X,
        batches=batches,
        ctrl_mask=ctrl_mask,
        fit_mask=fit_mask,
        cov_ctrl_mask=cov_ctrl_mask,
        reg=reg,
        kappa=kappa,
        l2_norm=False,
    )
    return harmony_correct(
        Z_zca,
        batches=batches,
        n_pcs=n_pcs,
        theta=theta,
        sigma=sigma,
        lamb=lamb,
        max_iter_harmony=max_iter_harmony,
        seed=seed,
        pre_standardized=True,
        l2_norm=l2_norm,
    )


def mad_zca_then_harmony_correct(
    X: np.ndarray,
    batches: Sequence[object],
    ctrl_mask: np.ndarray,
    fit_mask: Optional[np.ndarray] = None,
    cov_ctrl_mask: Optional[np.ndarray] = None,
    min_plate_ctrls: int = 5,
    reg: float = 0.1,
    kappa: float = 2.0,
    n_pcs: int = 100,
    theta: float = 2.0,
    sigma: float = 0.1,
    lamb: Optional[float] = None,
    max_iter_harmony: int = 20,
    seed: int = 42,
    l2_norm: bool = True,
) -> np.ndarray:
    """Hybrid pipeline: Per-Plate MAD -> Control ZCA-cor followed by Harmony alignment."""
    Z_mz = per_plate_mad_then_zca_cor_correct(
        X,
        batches=batches,
        ctrl_mask=ctrl_mask,
        fit_mask=fit_mask,
        cov_ctrl_mask=cov_ctrl_mask,
        min_plate_ctrls=min_plate_ctrls,
        reg=reg,
        kappa=kappa,
        l2_norm=False,
    )
    return harmony_correct(
        Z_mz,
        batches=batches,
        n_pcs=n_pcs,
        theta=theta,
        sigma=sigma,
        lamb=lamb,
        max_iter_harmony=max_iter_harmony,
        seed=seed,
        pre_standardized=True,
        l2_norm=l2_norm,
    )


# ---------------------------------------------------------------------------
# Batch-Mixing & Historical Representation Drift Diagnostics
# ---------------------------------------------------------------------------


def compute_batch_ilisi(
    Z: np.ndarray,
    batches: Sequence[object],
    k: int = 30,
    max_samples: int = 4000,
    seed: int = 42,
) -> Dict[str, float]:
    """Normalized Local Inverse Simpson's Index (iLISI) over cosine kNN neighborhoods.

    Returns both raw median iLISI (1 .. B_eff) and normalized ``ilisi_norm`` in [0, 1]
    where 0 = complete batch segregation and 1 = perfect uniform batch mixing.
    Evaluate strictly on shared negative/WT controls so biology does not confound mixing.
    """
    b_arr = np.asarray(batches, dtype=object)
    n = len(Z)
    uniq_b, counts = np.unique(b_arr, return_counts=True)
    n_batches = len(uniq_b)
    if n_batches <= 1 or n < 4:
        return {
            "ilisi_median": 1.0,
            "ilisi_norm": float("nan"),
            "n_batches": int(n_batches),
            "n_points": int(n),
        }

    if n > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_samples, replace=False)
        Z_sub = l2_normalize_rows(Z[idx])
        b_sub = b_arr[idx]
    else:
        Z_sub = l2_normalize_rows(Z)
        b_sub = b_arr

    _, inv = np.unique(b_sub, return_inverse=True)
    n_sub = len(Z_sub)
    k_eff = int(min(k, n_sub - 1))
    if k_eff < 2:
        return {
            "ilisi_median": 1.0,
            "ilisi_norm": float("nan"),
            "n_batches": int(n_batches),
            "n_points": int(n_sub),
        }

    # Exact cosine similarity matrix (fast for n_sub <= 4000)
    S = Z_sub @ Z_sub.T
    np.fill_diagonal(S, -np.inf)
    # Top-k nearest neighbors per row
    nn_idx = np.argpartition(-S, kth=k_eff - 1, axis=1)[:, :k_eff]
    nn_batches = inv[nn_idx]  # (n_sub, k_eff)

    # Exact Simpson index per point: LISI_i = 1 / sum_b p_{i,b}^2
    lisi = np.empty(n_sub, dtype=np.float64)
    for i in range(n_sub):
        bc = np.bincount(nn_batches[i], minlength=n_batches).astype(np.float64)
        p = bc / float(k_eff)
        lisi[i] = 1.0 / max(float(np.sum(p * p)), 1e-12)

    # Effective maximum LISI given global batch proportions (accounts for imbalanced batch sizes!)
    p_glob = np.bincount(inv, minlength=n_batches).astype(np.float64) / float(n_sub)
    max_lisi = 1.0 / max(float(np.sum(p_glob * p_glob)), 1e-12)
    med_lisi = float(np.median(lisi))
    norm_lisi = float(np.clip((med_lisi - 1.0) / max(max_lisi - 1.0, 1e-8), 0.0, 1.0))
    return {
        "ilisi_median": round(med_lisi, 4),
        "ilisi_max_eff": round(max_lisi, 4),
        "ilisi_norm": round(norm_lisi, 4),
        "n_batches": int(n_batches),
        "n_points": int(n_sub),
    }


def compute_batch_probe_auroc(
    Z: np.ndarray,
    batches: Sequence[object],
    n_splits: int = 5,
    max_samples: int = 4000,
    seed: int = 42,
) -> float:
    """Cross-validated linear batch predictability (macro OvR AUROC on shared controls).

    0.50 = batch signal completely eliminated; 1.00 = batch trivially separable.
    """
    b_arr = np.asarray(batches, dtype=object)
    uniq_b, counts = np.unique(b_arr, return_counts=True)
    # Keep batches with >= 2 samples for stratified CV
    valid_b = uniq_b[counts >= 2]
    if len(valid_b) < 2:
        return float("nan")
    keep = np.isin(b_arr, valid_b)
    Z_use = l2_normalize_rows(Z[keep])
    b_use = b_arr[keep]
    if len(Z_use) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(Z_use), size=max_samples, replace=False)
        Z_use = Z_use[idx]
        b_use = b_use[idx]

    uniq_v, y_b = np.unique(b_use, return_inverse=True)
    min_c = int(np.bincount(y_b).min())
    splits = min(n_splits, min_c)
    if splits < 2 or len(uniq_v) < 2:
        return float("nan")

    # Compact SVD projection when D > 128 so linear probe stays fast & un-overfit on CPU
    if Z_use.shape[1] > 128:
        k = min(64, Z_use.shape[0] - 1, Z_use.shape[1])
        Z_feat = PCA(n_components=k, random_state=seed).fit_transform(Z_use)
    else:
        Z_feat = Z_use

    skf = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
    probs = np.zeros((len(y_b), len(uniq_v)), dtype=np.float64)
    for tr, va in skf.split(Z_feat, y_b):
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
        clf.fit(Z_feat[tr], y_b[tr])
        probs[va] = clf.predict_proba(Z_feat[va])

    if len(uniq_v) == 2:
        return round(float(roc_auc_score(y_b, probs[:, 1])), 4)
    return round(float(roc_auc_score(y_b, probs, multi_class="ovr", average="macro")), 4)


def compute_historical_drift(
    Z_before: np.ndarray,
    Z_after: np.ndarray,
    max_points: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Quantify cpdrift (2026) historical representation drift when new batches are appended.

    Measures both direct vector drift (when dimensionality matches) and coordinate-free
    pairwise cosine similarity rank stability (Spearman rho & mean |delta sim|), which
    works identically even when PCA basis rotates upon refitting transductive methods!
    """
    Zb = l2_normalize_rows(Z_before)
    Za = l2_normalize_rows(Z_after)
    assert len(Zb) == len(Za), "Z_before and Z_after must cover the exact same historical rows"
    n = len(Zb)
    if n > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_points, replace=False)
        Zb = Zb[idx]
        Za = Za[idx]

    Sb = Zb @ Zb.T
    Sa = Za @ Za.T
    iu = np.triu_indices(len(Zb), k=1)
    sb_u = Sb[iu]
    sa_u = Sa[iu]
    rho = float(stats.spearmanr(sb_u, sa_u).statistic)
    mae_sim = float(np.mean(np.abs(sa_u - sb_u)))
    max_sim = float(np.max(np.abs(sa_u - sb_u)))

    out = {
        "pairwise_sim_spearman": round(rho, 6),
        "pairwise_sim_mae": round(mae_sim, 6),
        "pairwise_sim_max_abs": round(max_sim, 6),
    }
    if Zb.shape[1] == Za.shape[1]:
        cos_self = np.sum(Zb * Za, axis=1)
        out["mean_cosine_drift"] = round(float(np.mean(1.0 - cos_self)), 6)
    else:
        out["mean_cosine_drift"] = float("nan")
    return out


def compute_cell_density_r2(
    X: np.ndarray,
    cell_counts: Sequence[float],
    n_splits: int = 5,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0),
    seed: int = 42,
) -> Dict[str, float]:
    """Quantify cell-density / confluence confounding via cross-validated Ridge R^2 on log(1+n_cells)."""
    arr = np.asarray(X, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    y = np.log1p(np.maximum(np.asarray(cell_counts, dtype=np.float64), 0.0))
    valid = np.isfinite(y)
    arr = arr[valid]
    y = y[valid]
    n = len(y)
    if n < max(6, n_splits + 1) or float(np.std(y)) < 1e-8:
        return {"cv_r2": float("nan"), "spearman_rho": float("nan"), "n_points": int(n)}

    kf = KFold(n_splits=min(n_splits, n), shuffle=True, random_state=seed)
    oof = np.zeros(n, dtype=np.float64)
    for tr, va in kf.split(arr):
        mu = arr[tr].mean(axis=0)
        sd = arr[tr].std(axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        X_tr = (arr[tr] - mu) / sd
        X_va = (arr[va] - mu) / sd
        reg_m = RidgeCV(alphas=tuple(alphas))
        reg_m.fit(X_tr, y[tr])
        oof[va] = reg_m.predict(X_va)

    r2 = float(r2_score(y, oof))
    rho = float(stats.spearmanr(y, oof).statistic)
    return {
        "cv_r2": round(r2, 4),
        "spearman_rho": round(rho, 4),
        "n_points": int(n),
    }


__all__ = [
    "l2_normalize_rows",
    "oas_correlation_shrinkage",
    "raw_zscore_correct",
    "per_plate_mad_correct",
    "control_zca_cor_correct",
    "per_plate_mad_then_zca_cor_correct",
    "zca_cor_whiten_pre_normalized",
    "combat_eb_correct",
    "harmony_correct",
    "harmony_train_only_project",
    "zca_cor_then_harmony_correct",
    "mad_zca_then_harmony_correct",
    "compute_batch_ilisi",
    "compute_batch_probe_auroc",
    "compute_historical_drift",
    "compute_cell_density_r2",
]
