"""Reusable, zero-leakage multi-modal morphological feature fusion library.

Supports M >= 2 modalities (e.g. Classical Engineered descriptors + OpenPhenom + DINOv2/DINOv3)
across three fusion paradigms:
  A. Adaptive Early Fusion (naive 50/50, weight frontier, unsupervised dispersion SNR,
     Marchenko-Pastur spectral-excess SNR, effective-rank weighting, generalized power sphering)
  B. Cross-Modal Decorrelation & Subspace Fusion (two-stage joint ZCA-cor, compact PCA + joint
     ZCA-cor, asymmetric & sequential orthogonal residual fusion Deep + Eng_perp, Regularized CCA
     consensus + unique residuals)
  C. Similarity / Graph & Supervised Late/MKL Fusion (cosine Z-score weighted similarity,
     Reciprocal Rank Fusion [RRF], multi-view k-NN graph fusion for Harmonic SSL, LOPO-tuned
     per-block MKL linear models, and LOPO-tuned calibrated late logit/margin stacking)

Every unsupervised transform fits strictly on control wells (`ctrl_fit_mask`) and/or unlabeled
reference/training wells (`fit_unlab_mask`) — ZERO test labels are ever touched.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC

from paracell.batch_correction import oas_correlation_shrinkage

# ---------------------------------------------------------------------------
# Low-level linear algebra helpers
# ---------------------------------------------------------------------------


def l2_normalize(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, eps)


def sanitize_block(X: np.ndarray, fit_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Impute non-finite values with fit_mask median and drop zero-variance columns."""
    arr = np.asarray(X, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    med = np.nanmedian(arr[fit_mask], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    arr = np.where(np.isnan(arr), med[None, :], arr)
    sd = np.std(arr[fit_mask], axis=0)
    keep = np.isfinite(sd) & (sd > 1e-8)
    return arr[:, keep], keep


class FastZCAWhitener:
    """Exact regularized ZCA-cor / power sphering (R + reg * I)^{-beta} in O(min(n, d)^2 * max(n, d)).

    Automatically uses thin SVD when d > n (e.g., cpg0028: n=148, d=6076) and symmetric
    eigendecomposition of the d x d correlation matrix when n >= d (e.g., RxRx3-core: n=217k, d=2671).
    Supports fixed ``reg`` (additive default or convex correlation shrinkage) and analytical
    Chen et al. (2010) OAS shrinkage (``reg="oas"``).
    """

    def __init__(
        self,
        reg: Union[float, str] = 0.1,
        beta: float = 0.5,
        l2_norm: bool = True,
        clip: float = 10.0,
        shrinkage_mode: str = "additive",
    ):
        self.reg = reg if isinstance(reg, str) else float(reg)
        self.beta = float(beta)
        self.l2_norm = bool(l2_norm)
        self.clip = float(clip)
        if shrinkage_mode not in ("additive", "convex"):
            raise ValueError(
                f"shrinkage_mode must be 'additive' or 'convex'; got {shrinkage_mode!r}"
            )
        self.shrinkage_mode = shrinkage_mode

    def fit(self, X_ctrl: np.ndarray) -> "FastZCAWhitener":
        Xc = np.asarray(X_ctrl, dtype=np.float64)
        Xc = np.where(np.isfinite(Xc), Xc, 0.0)
        n, d = Xc.shape
        self.mu_ = np.mean(Xc, axis=0)
        sd = np.std(Xc, axis=0)
        self.sd_ = np.where(sd > 1e-8, sd, 1.0)
        Z = np.clip((Xc - self.mu_[None, :]) / self.sd_[None, :], -self.clip, self.clip)

        use_oas = isinstance(self.reg, str) and self.reg.lower() == "oas"
        if isinstance(self.reg, str) and not use_oas:
            raise ValueError(f"Unsupported reg={self.reg!r}; expected float or 'oas'.")
        use_convex = use_oas or (self.shrinkage_mode == "convex")

        if d > n:
            # Thin SVD on (n, d): R = (Z^T Z)/n = V diag(s^2/n) V^T
            _, S, Vt = np.linalg.svd(Z, full_matrices=False)
            eigvals = (S**2) / max(n, 1)
            lam = oas_correlation_shrinkage(eigvals, n0=n, p=d) if use_oas else float(self.reg)
            self.lam_ = float(lam)
            self.mode_ = "dual"
            self.V_ = Vt.T.astype(np.float64)  # (d, r)
            base = lam ** (-self.beta)
            self.base_ = float(base)
            eff = ((1.0 - lam) * eigvals + lam) if use_convex else (eigvals + lam)
            self.delta_ = (np.maximum(eff, 1e-12) ** (-self.beta)) - base
        else:
            R = (Z.T @ Z) / max(n, 1)
            R = 0.5 * (R + R.T)
            eigvals, evecs = np.linalg.eigh(R)
            eigvals = np.maximum(eigvals, 0.0)
            lam = oas_correlation_shrinkage(eigvals, n0=n, p=d) if use_oas else float(self.reg)
            self.lam_ = float(lam)
            eff = ((1.0 - lam) * eigvals + lam) if use_convex else (eigvals + lam)
            scale = np.maximum(eff, 1e-12) ** (-self.beta)
            self.mode_ = "primal"
            self.W_ = (evecs * scale[None, :]) @ evecs.T
        return self

    def transform(self, X: np.ndarray, chunk_size: int = 32768) -> np.ndarray:
        N, D = X.shape
        out = np.empty((N, D), dtype=np.float32)
        for s in range(0, N, chunk_size):
            e = min(s + chunk_size, N)
            xb = np.asarray(X[s:e], dtype=np.float64)
            xb = np.where(np.isfinite(xb), xb, 0.0)
            Z = np.clip((xb - self.mu_[None, :]) / self.sd_[None, :], -self.clip, self.clip)
            if self.mode_ == "dual":
                proj = Z @ self.V_
                W = self.base_ * Z + (proj * self.delta_[None, :]) @ self.V_.T
            else:
                W = Z @ self.W_
            W = np.clip(W, -self.clip, self.clip).astype(np.float32)
            if self.l2_norm:
                norms = np.linalg.norm(W, axis=1, keepdims=True)
                W = W / np.maximum(norms, 1e-8)
            out[s:e] = W
        return out


class CompactPCA:
    """Deterministic SVD/covariance PCA fitted on fit_mask (supports large N via chunked cov)."""

    def __init__(self, n_components: int = 64):
        self.n_components = int(n_components)

    def fit(self, X_fit: np.ndarray) -> "CompactPCA":
        Xf = np.asarray(X_fit, dtype=np.float64)
        Xf = np.where(np.isfinite(Xf), Xf, 0.0)
        n, d = Xf.shape
        k = min(self.n_components, d, max(1, n - 1))
        self.mu_ = np.mean(Xf, axis=0)
        Xc = Xf - self.mu_[None, :]
        if d > n:
            _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
            W = Vt[:k].T
        else:
            C = (Xc.T @ Xc) / max(n - 1, 1)
            C = 0.5 * (C + C.T)
            _, evecs = np.linalg.eigh(C)
            W = evecs[:, -k:][:, ::-1]
        # Canonical deterministic sign
        max_idx = np.argmax(np.abs(W), axis=0)
        signs = np.sign(W[max_idx, np.arange(W.shape[1])])
        signs = np.where(signs == 0, 1.0, signs)
        self.W_ = (W * signs[None, :]).astype(np.float64)
        return self

    def transform(self, X: np.ndarray, chunk_size: int = 32768) -> np.ndarray:
        N = X.shape[0]
        k = self.W_.shape[1]
        out = np.empty((N, k), dtype=np.float32)
        for s in range(0, N, chunk_size):
            e = min(s + chunk_size, N)
            xb = np.asarray(X[s:e], dtype=np.float64)
            xb = np.where(np.isfinite(xb), xb, 0.0)
            out[s:e] = ((xb - self.mu_[None, :]) @ self.W_).astype(np.float32)
        return out


# ---------------------------------------------------------------------------
# A. Unsupervised Modality Signal-to-Noise Estimators (ZERO test labels!)
# ---------------------------------------------------------------------------


def compute_unsupervised_weights(
    blocks: Dict[str, np.ndarray],
    ctrl_mask: np.ndarray,
    pert_mask: np.ndarray,
    max_sample: int = 8000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Estimate zero-label modality energy weights from control-vs-perturbation structure.

    Returns dict of weight schemes:
      - 'snr_disp_lin' / 'snr_disp_sq': robust perturbation-to-control cosine distance SNR
      - 'spectral_excess': Marchenko-Pastur top-eigenvalue excess variance ratio above controls
      - 'eff_rank': sqrt(participation ratio) of perturbation covariance
    All computed strictly from `ctrl_mask` and unlabeled `pert_mask` (NEVER perturbation IDs).
    """
    rng = np.random.default_rng(seed)
    c_idx = np.flatnonzero(ctrl_mask)
    p_idx = np.flatnonzero(pert_mask)
    if len(c_idx) > max_sample:
        c_idx = rng.choice(c_idx, size=max_sample, replace=False)
    if len(p_idx) > max_sample:
        p_idx = rng.choice(p_idx, size=max_sample, replace=False)

    disp_scores: Dict[str, float] = {}
    spec_scores: Dict[str, float] = {}
    rank_scores: Dict[str, float] = {}

    for name, Z in blocks.items():
        Zc = np.asarray(Z[c_idx], dtype=np.float64)
        Zp = np.asarray(Z[p_idx], dtype=np.float64)

        # 1. Robust dispersion SNR relative to control centroid
        mu_c = Zc.mean(axis=0)
        mu_norm = float(np.linalg.norm(mu_c))
        if mu_norm > 1e-8:
            mu_c = mu_c / mu_norm
        dc = 1.0 - (Zc @ mu_c)
        dp = 1.0 - (Zp @ mu_c)
        med_c = float(np.median(dc))
        mad_c = float(np.median(np.abs(dc - med_c))) * 1.4826 + 1e-6
        med_p = float(np.median(dp))
        snr = max(0.05, (med_p - med_c) / mad_c)
        disp_scores[name] = snr

        # 2. Spectral excess & effective rank via compact SVD of centered controls & perturbations
        # Subsample columns if huge? No, SVD on min(n, d) using at most 1500 rows is <0.05s!
        m_c = min(len(Zc), 1200)
        m_p = min(len(Zp), 1200)
        Zc_s = Zc[:m_c] - Zc[:m_c].mean(axis=0, keepdims=True)
        Zp_s = Zp[:m_p] - Zp[:m_p].mean(axis=0, keepdims=True)

        # Compute Gram eigenvalues (m x m) -> identical non-zero eigenvalues to covariance!
        Gc = (Zc_s @ Zc_s.T) / max(m_c - 1, 1)
        Gp = (Zp_s @ Zp_s.T) / max(m_p - 1, 1)
        ec = np.sort(np.maximum(np.linalg.eigvalsh(0.5 * (Gc + Gc.T)), 0.0))[::-1]
        ep = np.sort(np.maximum(np.linalg.eigvalsh(0.5 * (Gp + Gp.T)), 0.0))[::-1]

        k_top = min(15, len(ec), len(ep))
        # Ratio of top-k structured perturbation variance vs top-k control variance
        ratio = (ep[:k_top] + 1e-6) / (ec[:k_top] + 1e-6)
        excess = float(np.mean(np.maximum(ratio - 1.0, 0.0)))
        spec_scores[name] = max(0.05, excess)

        # Effective rank (participation ratio) of perturbation covariance
        s1 = float(ep.sum())
        s2 = float((ep**2).sum()) + 1e-12
        r_eff = (s1 * s1) / s2
        rank_scores[name] = math.sqrt(max(1.0, r_eff))

    def _norm(d: Dict[str, float], power: float = 1.0) -> Dict[str, float]:
        vals = {k: max(1e-6, v) ** power for k, v in d.items()}
        tot = sum(vals.values())
        return {k: v / tot for k, v in vals.items()}

    return {
        "snr_disp_lin": _norm(disp_scores, 1.0),
        "snr_disp_sq": _norm(disp_scores, 2.0),
        "spectral_excess_lin": _norm(spec_scores, 1.0),
        "spectral_excess_sq": _norm(spec_scores, 2.0),
        "eff_rank": _norm(rank_scores, 1.0),
        "_raw_disp": disp_scores,
        "_raw_spec": spec_scores,
        "_raw_rank": rank_scores,
    }


# ---------------------------------------------------------------------------
# B. Early, Cross-Modal Whitened, Orthogonal Residual, and RCCA Fusion
# ---------------------------------------------------------------------------


def fuse_early_weighted(
    blocks: Dict[str, np.ndarray],
    weights: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Energy-weighted concatenation of already L2-normalized blocks: [sqrt(w_m) Z_m] -> L2."""
    keys = list(blocks.keys())
    if weights is None:
        w = {k: 1.0 / len(keys) for k in keys}
    else:
        tot = sum(max(0.0, float(weights.get(k, 0.0))) for k in keys)
        w = {k: max(0.0, float(weights.get(k, 0.0))) / max(tot, 1e-12) for k in keys}
    parts = [
        np.asarray(blocks[k], dtype=np.float32) * np.float32(math.sqrt(w[k]))
        for k in keys
        if w[k] > 0
    ]
    return l2_normalize(np.concatenate(parts, axis=1))


def fuse_joint_zca(
    blocks: Dict[str, np.ndarray],
    fit_ctrl_mask: np.ndarray,
    weights: Optional[Dict[str, float]] = None,
    reg: float = 0.1,
    beta: float = 0.5,
) -> np.ndarray:
    """Two-stage cross-modal ZCA-cor: weighted concat -> second-stage control-fitted ZCA-cor.

    Removes cross-modal off-diagonal covariance Sigma_{ab} so redundant variance is never
    double-counted in cosine similarity or linear models.
    """
    Z_cat = fuse_early_weighted(blocks, weights=weights)
    w2 = FastZCAWhitener(reg=reg, beta=beta, l2_norm=True)
    w2.fit(Z_cat[fit_ctrl_mask])
    return w2.transform(Z_cat)


def fuse_joint_pca_zca(
    blocks: Dict[str, np.ndarray],
    fit_ctrl_mask: np.ndarray,
    fit_unlab_mask: np.ndarray,
    k_per_block: int = 64,
    weights: Optional[Dict[str, float]] = None,
    reg: float = 0.1,
) -> np.ndarray:
    """Compact per-block PCA (fitted on unlabeled reference/train wells) -> energy balance -> joint ZCA."""
    keys = list(blocks.keys())
    if weights is None:
        w = {k: 1.0 / len(keys) for k in keys}
    else:
        tot = sum(max(0.0, float(weights.get(k, 0.0))) for k in keys)
        w = {k: max(0.0, float(weights.get(k, 0.0))) / max(tot, 1e-12) for k in keys}

    proj_blocks = []
    for k in keys:
        if w[k] <= 0:
            continue
        pca = CompactPCA(n_components=min(k_per_block, blocks[k].shape[1]))
        pca.fit(blocks[k][fit_unlab_mask])
        pk = l2_normalize(pca.transform(blocks[k]))
        proj_blocks.append(pk * np.float32(math.sqrt(w[k])))
    P_cat = np.concatenate(proj_blocks, axis=1)
    w2 = FastZCAWhitener(reg=reg, beta=0.5, l2_norm=True)
    w2.fit(P_cat[fit_ctrl_mask])
    return w2.transform(P_cat)


def compute_orthogonal_residual(
    primary: np.ndarray,
    secondary: np.ndarray,
    fit_mask: np.ndarray,
    fit_ctrl_mask: np.ndarray,
    ridge: float = 1.0,
    reg: float = 0.1,
    pca_cap: int = 256,
) -> np.ndarray:
    """Regress `secondary` onto `primary` strictly on `fit_mask` via ridge regression,
    return control-whitened unit-L2 residual S_perp = ZCA(S - P W).
    """
    P_fit = np.asarray(primary[fit_mask], dtype=np.float64)
    S_fit = np.asarray(secondary[fit_mask], dtype=np.float64)

    # Project primary to compact PCA if very wide so ridge solve is instant & well-conditioned
    if P_fit.shape[1] > pca_cap:
        pca_p = CompactPCA(n_components=min(pca_cap, P_fit.shape[0] - 1, P_fit.shape[1]))
        pca_p.fit(P_fit)
        Pp_fit = pca_p.transform(P_fit).astype(np.float64)
        Pp_all = pca_p.transform(primary).astype(np.float64)
    else:
        Pp_fit = P_fit
        Pp_all = np.asarray(primary, dtype=np.float64)

    mu_p = Pp_fit.mean(axis=0, keepdims=True)
    mu_s = S_fit.mean(axis=0, keepdims=True)
    Pp_c = Pp_fit - mu_p
    S_c = S_fit - mu_s

    dp = Pp_c.shape[1]
    A = (Pp_c.T @ Pp_c) / max(len(Pp_c), 1) + ridge * np.eye(dp, dtype=np.float64)
    B = (Pp_c.T @ S_c) / max(len(Pp_c), 1)
    W = np.linalg.solve(A, B)  # (dp, ds)

    # Chunked residual subtraction
    N, ds = secondary.shape
    R = np.empty((N, ds), dtype=np.float32)
    for s in range(0, N, 32768):
        e = min(s + 32768, N)
        pred = (Pp_all[s:e] - mu_p) @ W + mu_s
        R[s:e] = (np.asarray(secondary[s:e], dtype=np.float64) - pred).astype(np.float32)

    whit = FastZCAWhitener(reg=reg, beta=0.5, l2_norm=True)
    whit.fit(R[fit_ctrl_mask])
    return whit.transform(R)


def fuse_orthogonal_residual(
    primary: np.ndarray,
    secondaries: Sequence[np.ndarray],
    fit_mask: np.ndarray,
    fit_ctrl_mask: np.ndarray,
    alpha_sec: float = 0.25,
    ridge: float = 1.0,
    reg: float = 0.1,
) -> np.ndarray:
    """Sequential orthogonal residual fusion: [sqrt(1-alpha)*P, sqrt(alpha/K)*S1_perp, ...].

    Guarantees secondary blocks contribute strictly orthogonal physical/visual variance not
    already explained by the primary backbone.
    """
    if not secondaries:
        return l2_normalize(primary)
    base = l2_normalize(primary)
    res_list = []
    accum = base
    for sec in secondaries:
        r_perp = compute_orthogonal_residual(
            accum, sec, fit_mask=fit_mask, fit_ctrl_mask=fit_ctrl_mask, ridge=ridge, reg=reg
        )
        res_list.append(r_perp)
        accum = np.concatenate([accum, r_perp], axis=1)

    w_p = max(1e-6, 1.0 - float(alpha_sec))
    w_s = max(1e-6, float(alpha_sec) / len(res_list))
    parts = [base * np.float32(math.sqrt(w_p))] + [r * np.float32(math.sqrt(w_s)) for r in res_list]
    return l2_normalize(np.concatenate(parts, axis=1))


def fuse_orth_plus_soft_zca(
    primary: np.ndarray,
    secondaries: Sequence[np.ndarray],
    fit_mask: np.ndarray,
    fit_ctrl_mask: np.ndarray,
    alpha_sec: float = 0.25,
    beta: float = 0.25,
    ridge: float = 1.0,
    reg: Union[float, str] = 0.1,
) -> np.ndarray:
    """Sequential orthogonal residual fusion followed by soft power ZCA-cor sphering (beta=0.25)."""
    Z_or = fuse_orthogonal_residual(
        primary,
        secondaries,
        fit_mask=fit_mask,
        fit_ctrl_mask=fit_ctrl_mask,
        alpha_sec=alpha_sec,
        ridge=ridge,
        reg=reg if isinstance(reg, float) else 0.1,
    )
    whit = FastZCAWhitener(reg=reg, beta=beta, l2_norm=True).fit(Z_or[fit_ctrl_mask])
    return whit.transform(Z_or)


def fuse_rcca(
    block_a: np.ndarray,
    block_b: np.ndarray,
    fit_mask: np.ndarray,
    fit_ctrl_mask: np.ndarray,
    n_comp: int = 48,
    pca_pre: int = 128,
    cca_reg: float = 0.25,
    reg_zca: float = 0.1,
    mode: str = "consensus_plus_unique",
) -> np.ndarray:
    """Regularized Canonical Correlation Analysis (RCCA) cross-modal fusion (100% zero-label).

    Fits regularized CCA on compact PCA subspaces strictly on `fit_mask`:
      - mode='consensus': average canonical variates 0.5*(A*U + B*V) (corroborated signal only)
      - mode='consensus_plus_unique': [sqrt(0.5)*consensus, sqrt(0.25)*A_unique, sqrt(0.25)*B_unique]
    """
    n_fit = int(fit_mask.sum())
    kp_a = min(pca_pre, block_a.shape[1], max(4, n_fit - 2))
    kp_b = min(pca_pre, block_b.shape[1], max(4, n_fit - 2))

    pa = CompactPCA(n_components=kp_a).fit(block_a[fit_mask])
    pb = CompactPCA(n_components=kp_b).fit(block_b[fit_mask])
    A_all = pa.transform(block_a).astype(np.float64)
    B_all = pb.transform(block_b).astype(np.float64)

    Af = A_all[fit_mask]
    Bf = B_all[fit_mask]
    Af = Af - Af.mean(axis=0, keepdims=True)
    Bf = Bf - Bf.mean(axis=0, keepdims=True)

    nf = max(len(Af) - 1, 1)
    Caa = (Af.T @ Af) / nf + cca_reg * np.eye(kp_a)
    Cbb = (Bf.T @ Bf) / nf + cca_reg * np.eye(kp_b)
    Cab = (Af.T @ Bf) / nf

    ea, va = np.linalg.eigh(0.5 * (Caa + Caa.T))
    eb, vb = np.linalg.eigh(0.5 * (Cbb + Cbb.T))
    inv_a = (va * (np.maximum(ea, 1e-8) ** -0.5)[None, :]) @ va.T
    inv_b = (vb * (np.maximum(eb, 1e-8) ** -0.5)[None, :]) @ vb.T

    M = inv_a @ Cab @ inv_b
    U_s, svals, Vt_s = np.linalg.svd(M, full_matrices=False)
    k = min(n_comp, len(svals))
    # Weight each canonical pair by its canonical correlation sqrt(r_k) so weak noise pairs fade out
    corrs = np.clip(svals[:k], 0.0, 1.0)
    U = inv_a @ U_s[:, :k]
    V = inv_b @ Vt_s[:k, :].T

    Aa_c = A_all - A_all[fit_mask].mean(axis=0, keepdims=True)
    Bb_c = B_all - B_all[fit_mask].mean(axis=0, keepdims=True)
    Za_can = (Aa_c @ U) * np.sqrt(corrs + 1e-4)[None, :]
    Zb_can = (Bb_c @ V) * np.sqrt(corrs + 1e-4)[None, :]
    consensus = 0.5 * (Za_can + Zb_can)

    w_con = FastZCAWhitener(reg=reg_zca, beta=0.5, l2_norm=True).fit(consensus[fit_ctrl_mask])
    Z_con = w_con.transform(consensus)
    if mode == "consensus":
        return Z_con

    # Unique residuals orthogonal to consensus
    A_uniq = compute_orthogonal_residual(
        Z_con, block_a, fit_mask, fit_ctrl_mask, ridge=1.0, reg=reg_zca
    )
    B_uniq = compute_orthogonal_residual(
        Z_con, block_b, fit_mask, fit_ctrl_mask, ridge=1.0, reg=reg_zca
    )
    return l2_normalize(
        np.concatenate(
            [
                Z_con * np.float32(math.sqrt(0.50)),
                A_uniq * np.float32(math.sqrt(0.25)),
                B_uniq * np.float32(math.sqrt(0.25)),
            ],
            axis=1,
        )
    )


# ---------------------------------------------------------------------------
# C. Similarity / Graph-Level Fusion (Zero-Label for Retrieval & Graph SSL)
# ---------------------------------------------------------------------------


def fuse_similarity_zscore(
    sims: Dict[str, np.ndarray],
    weights: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Off-diagonal Z-score standardized weighted sum of similarity matrices."""
    keys = list(sims.keys())
    if weights is None:
        w = {k: 1.0 / len(keys) for k in keys}
    else:
        tot = sum(max(0.0, float(weights.get(k, 0.0))) for k in keys)
        w = {k: max(0.0, float(weights.get(k, 0.0))) / max(tot, 1e-12) for k in keys}

    out = None
    for k in keys:
        if w[k] <= 0:
            continue
        S = np.asarray(sims[k], dtype=np.float64)
        mask = np.ones_like(S, dtype=bool)
        if S.shape[0] == S.shape[1]:
            np.fill_diagonal(mask, False)
        mu = float(S[mask].mean())
        sd = float(S[mask].std()) + 1e-8
        Zs = (S - mu) / sd
        out = w[k] * Zs if out is None else out + w[k] * Zs
    return out.astype(np.float64)


def fuse_similarity_rrf(
    sims: Dict[str, np.ndarray],
    weights: Optional[Dict[str, float]] = None,
    k0: float = 20.0,
) -> np.ndarray:
    """Row-wise Reciprocal Rank Fusion (RRF): sum_m w_m / (k0 + rank_m(i, j)).

    Completely invariant to modality dimensionality, scale, and similarity hubness.
    """
    keys = list(sims.keys())
    if weights is None:
        w = {k: 1.0 / len(keys) for k in keys}
    else:
        tot = sum(max(0.0, float(weights.get(k, 0.0))) for k in keys)
        w = {k: max(0.0, float(weights.get(k, 0.0))) / max(tot, 1e-12) for k in keys}

    out = None
    for k in keys:
        if w[k] <= 0:
            continue
        S = np.asarray(sims[k], dtype=np.float64)
        n_q, n_c = S.shape
        order = np.argsort(-S, axis=1)
        ranks = np.empty_like(order, dtype=np.float64)
        rows = np.arange(n_q)[:, None]
        ranks[rows, order] = np.arange(1, n_c + 1, dtype=np.float64)[None, :]
        rrf = w[k] / (k0 + ranks)
        out = rrf if out is None else out + rrf
    # Symmetrize if square
    if out.shape[0] == out.shape[1]:
        out = 0.5 * (out + out.T)
    return out


# ---------------------------------------------------------------------------
# D. Supervised Zero-Leakage LOPO-CV Modality-Aware Fusion (for cpg0028)
# ---------------------------------------------------------------------------


def choose_youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Choose classification threshold maximizing balanced accuracy (Youden J) on training OOF."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    qs = np.unique(np.quantile(p, np.linspace(0.05, 0.95, 91)))
    best_t, best_j = 0.5, -2.0
    for t in qs:
        pred = (p >= t).astype(int)
        tpr = float(((pred == 1) & (y == 1)).sum()) / max(1, int((y == 1).sum()))
        tnr = float(((pred == 0) & (y == 0)).sum()) / max(1, int((y == 0).sum()))
        j = tpr + tnr - 1.0
        if j > best_j:
            best_j = j
            best_t = float(t)
    return best_t


def fit_lopo_balanced_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    plates_train: np.ndarray,
    c_grid: Tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0),
) -> Tuple[LogisticRegression, float, float, np.ndarray, float]:
    """LOPO-CV L2 LogisticRegression with class_weight='balanced' + OOF logits + Youden threshold."""
    uniq_p = np.unique(plates_train)
    best_c, best_auc = 1.0, -1.0
    best_oof_logits = np.zeros(len(y_train), dtype=np.float64)
    best_oof_probs = np.zeros(len(y_train), dtype=np.float64)

    for c in c_grid:
        oof_l = np.zeros(len(y_train), dtype=np.float64)
        oof_p = np.zeros(len(y_train), dtype=np.float64)
        aucs = []
        for p in uniq_p:
            va = plates_train == p
            tr = ~va
            clf = LogisticRegression(
                C=c, class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=42
            )
            clf.fit(X_train[tr], y_train[tr])
            dec = clf.decision_function(X_train[va])
            pr = clf.predict_proba(X_train[va])[:, 1]
            oof_l[va] = dec
            oof_p[va] = pr
            aucs.append(float(roc_auc_score(y_train[va], pr)))
        m_auc = float(np.mean(aucs))
        if m_auc > best_auc:
            best_auc = m_auc
            best_c = c
            best_oof_logits = oof_l
            best_oof_probs = oof_p

    thresh = choose_youden_threshold(y_train, best_oof_probs)
    final_clf = LogisticRegression(
        C=best_c, class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=42
    )
    final_clf.fit(X_train, y_train)
    return final_clf, best_c, best_auc, best_oof_logits, thresh


def fit_lopo_balanced_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    plates_train: np.ndarray,
    c_grid: Tuple[float, ...] = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0),
) -> Tuple[LinearSVC, float, float, np.ndarray, float]:
    """LOPO-CV balanced LinearSVC + OOF standardized margins + Youden threshold."""
    uniq_p = np.unique(plates_train)
    best_c, best_auc = 1.0, -1.0
    best_oof = np.zeros(len(y_train), dtype=np.float64)

    for c in c_grid:
        oof = np.zeros(len(y_train), dtype=np.float64)
        aucs = []
        for p in uniq_p:
            va = plates_train == p
            tr = ~va
            clf = LinearSVC(C=c, class_weight="balanced", max_iter=5000, random_state=42)
            clf.fit(X_train[tr], y_train[tr])
            dec = clf.decision_function(X_train[va])
            oof[va] = dec
            aucs.append(float(roc_auc_score(y_train[va], dec)))
        m_auc = float(np.mean(aucs))
        if m_auc > best_auc:
            best_auc = m_auc
            best_c = c
            best_oof = oof

    oof_p = 1.0 / (1.0 + np.exp(-np.clip(best_oof, -20.0, 20.0)))
    thresh = choose_youden_threshold(y_train, oof_p)
    final_clf = LinearSVC(C=best_c, class_weight="balanced", max_iter=5000, random_state=42)
    final_clf.fit(X_train, y_train)
    return final_clf, best_c, best_auc, best_oof, thresh


def fit_lopo_simplex_stack(
    oof_scores: Dict[str, np.ndarray],
    all_scores: Dict[str, np.ndarray],
    y_train: np.ndarray,
    plates_train: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float], float, float]:
    """Combine modality OOF logits/margins via LOPO-CV-optimal non-negative simplex weights.

    Standardizes each modality's logits using ONLY training OOF mean/std before combining,
    then picks simplex weights maximizing mean LOPO plate AUROC (zero test leakage!).
    """
    keys = list(oof_scores.keys())
    z_oof = {}
    z_all = {}
    for k in keys:
        mu = float(np.mean(oof_scores[k]))
        sd = float(np.std(oof_scores[k])) + 1e-8
        z_oof[k] = (oof_scores[k] - mu) / sd
        z_all[k] = (all_scores[k] - mu) / sd

    uniq_p = np.unique(plates_train)
    if len(keys) == 2:
        grid = [(w, 1.0 - w) for w in np.linspace(0.0, 1.0, 41)]
    elif len(keys) == 3:
        grid = []
        for w0 in np.linspace(0.0, 1.0, 11):
            for w1 in np.linspace(0.0, 1.0 - w0, 11):
                w2 = max(0.0, 1.0 - w0 - w1)
                if abs(w0 + w1 + w2 - 1.0) < 1e-6:
                    grid.append((w0, w1, w2))
    else:
        grid = [tuple([1.0 / len(keys)] * len(keys))]

    best_w = grid[0]
    best_auc = -1.0
    best_oof_blend = np.zeros(len(y_train), dtype=np.float64)
    for ws in grid:
        blend = sum(w * z_oof[k] for w, k in zip(ws, keys))
        aucs = [
            float(roc_auc_score(y_train[plates_train == p], blend[plates_train == p]))
            for p in uniq_p
        ]
        m_auc = float(np.mean(aucs))
        if m_auc > best_auc + 1e-9:
            best_auc = m_auc
            best_w = ws
            best_oof_blend = blend

    all_blend = sum(w * z_all[k] for w, k in zip(best_w, keys))
    probs_oof = 1.0 / (1.0 + np.exp(-np.clip(best_oof_blend, -20.0, 20.0)))
    probs_all = 1.0 / (1.0 + np.exp(-np.clip(all_blend, -20.0, 20.0)))
    thresh = choose_youden_threshold(y_train, probs_oof)
    return probs_all, {k: round(float(w), 4) for k, w in zip(keys, best_w)}, best_auc, thresh


def fit_lopo_mkl_block_ridge(
    Z_blocks: Dict[str, np.ndarray],
    tr_mask: np.ndarray,
    y_train: np.ndarray,
    plates_train: np.ndarray,
    w_grid: Tuple[float, ...] = (0.05, 0.15, 0.25, 0.40, 0.50, 0.65, 0.80, 0.90, 0.95),
    c_grid: Tuple[float, ...] = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
) -> Tuple[np.ndarray, Dict[str, object], float, float]:
    """Linear Multiple Kernel Learning (MKL) / Group-Penalized Early Logistic Regression.

    Jointly tunes per-block energy weight (equivalently separate L2 ridge penalties per block)
    and global C strictly inside training LOPO-CV.
    """
    keys = list(Z_blocks.keys())
    assert len(keys) == 2, "fit_lopo_mkl_block_ridge currently expects 2 blocks"
    k0, k1 = keys
    Z0, Z1 = Z_blocks[k0], Z_blocks[k1]
    uniq_p = np.unique(plates_train)

    best_cfg = {"w1": 0.5, "C": 1.0}
    best_auc = -1.0
    best_oof_p = np.zeros(len(y_train), dtype=np.float64)

    for w1 in w_grid:
        w0 = 1.0 - w1
        Z_cat = l2_normalize(
            np.concatenate([Z0 * np.float32(math.sqrt(w0)), Z1 * np.float32(math.sqrt(w1))], axis=1)
        )
        X_tr = Z_cat[tr_mask]
        for c in c_grid:
            oof_p = np.zeros(len(y_train), dtype=np.float64)
            aucs = []
            for p in uniq_p:
                va = plates_train == p
                tr = ~va
                clf = LogisticRegression(
                    C=c, class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=42
                )
                clf.fit(X_tr[tr], y_train[tr])
                pr = clf.predict_proba(X_tr[va])[:, 1]
                oof_p[va] = pr
                aucs.append(float(roc_auc_score(y_train[va], pr)))
            m_auc = float(np.mean(aucs))
            if m_auc > best_auc + 1e-9:
                best_auc = m_auc
                best_cfg = {f"w_{k0}": round(w0, 3), f"w_{k1}": round(w1, 3), "C": float(c)}
                best_oof_p = oof_p

    w1_best = best_cfg[f"w_{k1}"]
    w0_best = best_cfg[f"w_{k0}"]
    Z_best = l2_normalize(
        np.concatenate(
            [Z0 * np.float32(math.sqrt(w0_best)), Z1 * np.float32(math.sqrt(w1_best))], axis=1
        )
    )
    final_clf = LogisticRegression(
        C=best_cfg["C"], class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=42
    )
    final_clf.fit(Z_best[tr_mask], y_train)
    probs_all = final_clf.predict_proba(Z_best)[:, 1]
    thresh = choose_youden_threshold(y_train, best_oof_p)
    return probs_all, best_cfg, best_auc, thresh
