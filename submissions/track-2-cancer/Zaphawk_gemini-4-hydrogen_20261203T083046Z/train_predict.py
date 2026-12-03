"""Track 2 (Human Cancer Drug Response) - Option A leak-free deterministic pipeline.

Architecture (verified incrementally across 10-seed 5-fold per-fold cold-cell CV):
  1. Strictly train-fitted multi-view cell-line kernels:
     - Linear standardized gene expression (35%)
     - Normal-score quantile rank transform with midrank tie handling (40%)
     - Active-expression clipped view (25%)
     - Standardized hotspot + damaging mutation view (9%)
     Missing training responses (~3%) are imputed inside fit via soft-thresholded SVD.
  2. Multi-output KRR with exact closed-form Leave-One-Out (LOO) predictions & per-drug SNR.
  3. Benjamini-Hochberg FDR (q=0.10) soft-shrunk sparse biomarker boost on LOO residuals.
  4. LOO-SNR-normalized cross-drug smoothing combining empirical response correlation,
     LOO prediction correlation, and Morgan fingerprint Tanimoto similarity, with adaptive
     self-weight protection for high-SNR targeted / hotspot-mutation drugs.

Contract:
  python train_predict.py <features_file> <out_csv>
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import sys
import time
from pathlib import Path
from statistics import NormalDist
from typing import Tuple

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
PROBS_101 = np.linspace(0.005, 0.995, 101)
NORMAL_SCORES_101 = np.array([NormalDist().inv_cdf(float(p)) for p in PROBS_101], dtype=np.float64)


def _svd_impute(Yz: np.ndarray, mask: np.ndarray, rank: int = 8, n_iter: int = 6, shrink: float = 2.5) -> np.ndarray:
    """Deterministic soft-thresholded low-rank SVD imputation fitted strictly on training Y."""
    Yfill = np.where(mask, Yz, 0.0)
    _, d = Yfill.shape
    rng = np.random.default_rng(42)
    q_dim = min(rank + 6, d)
    Q, _ = np.linalg.qr(rng.standard_normal((d, q_dim)))
    for _ in range(n_iter):
        for _ in range(2):
            Z, _ = np.linalg.qr(Yfill @ Q)
            Q, _ = np.linalg.qr(Yfill.T @ Z)
        B = Z.T @ Yfill
        ub, s, vt = np.linalg.svd(B, full_matrices=False)
        s_use = np.maximum(s[:rank] - shrink, 0.0)
        recon = ((Z @ ub[:, :rank]) * s_use) @ vt[:rank, :]
        Yfill = np.where(mask, Yz, recon)
    return Yfill


def _standardize(Xtr: np.ndarray, Xte: np.ndarray, floor: float) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(Xtr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    tr_c = np.where(np.isfinite(Xtr), Xtr, mu[None, :])
    te_c = np.where(np.isfinite(Xte), Xte, mu[None, :])
    sd = np.maximum(tr_c.std(axis=0), floor)
    return (tr_c - mu[None, :]) / sd[None, :], (te_c - mu[None, :]) / sd[None, :]


def _build_multiview_kernels(
    Xtr_expr: np.ndarray,
    Xtr_mut: np.ndarray,
    Xte_expr: np.ndarray,
    Xte_mut: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit all expression/mutation transforms strictly on Xtr and return (Ktr, Kte, Xtr_all, Xte_all)."""
    med = np.nanmedian(Xtr_expr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr_e = np.where(np.isfinite(Xtr_expr), Xtr_expr, med[None, :])
    te_e = np.where(np.isfinite(Xte_expr), Xte_expr, med[None, :])

    tr_m = np.nan_to_num(Xtr_mut)
    te_m = np.nan_to_num(Xte_mut)

    tr_ez, te_ez = _standardize(tr_e, te_e, floor=0.30)
    tr_mz, te_mz = _standardize(tr_m, te_m, floor=0.22)

    tr_rank = np.empty_like(tr_e)
    te_rank = np.empty_like(te_e)
    tr_floor = np.maximum(tr_e, 0.03)
    te_floor = np.maximum(te_e, 0.03)
    knots = np.quantile(tr_floor, PROBS_101, axis=0)
    for j in range(tr_e.shape[1]):
        vals, first, counts = np.unique(knots[:, j], return_index=True, return_counts=True)
        scores = NORMAL_SCORES_101[first + counts // 2]
        tr_rank[:, j] = np.interp(tr_floor[:, j], vals, scores)
        te_rank[:, j] = np.interp(te_floor[:, j], vals, scores)
    tr_rz, te_rz = _standardize(tr_rank, te_rank, floor=0.01)

    tr_act_raw, te_act_raw = _standardize(np.maximum(tr_e, 2.0), np.maximum(te_e, 2.0), floor=0.01)
    tr_az = np.clip(tr_act_raw, -6.0, 6.0)
    te_az = np.clip(te_act_raw, -6.0, 6.0)

    def trace_norm_kernel(Ztr: np.ndarray, Zte: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu = Ztr.mean(axis=0, keepdims=True)
        A = Ztr - mu
        B = Zte - mu
        scale = max(float(np.square(A).sum()) / len(A), 1e-10)
        return (A @ A.T) / scale, (B @ A.T) / scale

    Ktr_e, Kte_e = trace_norm_kernel(tr_ez, te_ez)
    Ktr_r, Kte_r = trace_norm_kernel(tr_rz, te_rz)
    Ktr_a, Kte_a = trace_norm_kernel(tr_az, te_az)
    Ktr_m, Kte_m = trace_norm_kernel(tr_mz, te_mz)

    Ktr = 0.35 * Ktr_e + 0.40 * Ktr_r + 0.25 * Ktr_a + 0.09 * Ktr_m
    Kte = 0.35 * Kte_e + 0.40 * Kte_r + 0.25 * Kte_a + 0.09 * Kte_m

    Xtr_all = np.clip(np.column_stack([tr_ez, tr_mz]), -6.0, 6.0)
    Xte_all = np.clip(np.column_stack([te_ez, te_mz]), -6.0, 6.0)
    return Ktr, Kte, Xtr_all, Xte_all


def fit_predict(
    Xtr_expr: np.ndarray,
    Xtr_mut: np.ndarray,
    Ytr: np.ndarray,
    Xte_expr: np.ndarray,
    Xte_mut: np.ndarray,
    FP: np.ndarray,
) -> np.ndarray:
    """Fit multi-view KRR + FDR residual biomarker boost + protected drug-graph smoothing."""
    mu_y = np.nanmean(Ytr, axis=0)
    sd_y = np.maximum(np.nanstd(Ytr, axis=0), 1e-8)
    Yz = (Ytr - mu_y[None, :]) / sd_y[None, :]
    mask = ~np.isnan(Yz)
    Yf = _svd_impute(Yz, mask, rank=8, n_iter=6, shrink=2.5)
    Yf = Yf - Yf.mean(axis=0, keepdims=True)

    Ktr, Kte, Xtr_all, Xte_all = _build_multiview_kernels(Xtr_expr, Xtr_mut, Xte_expr, Xte_mut)
    n = len(Ktr)
    lam = 2.0 * (float(np.trace(Ktr)) / n)

    evals, evecs = np.linalg.eigh(Ktr)
    evals = np.maximum(evals, 0.0)
    UtY = evecs.T @ Yf
    P_base = (Kte @ evecs) @ ((1.0 / (evals + lam))[:, None] * UtY)

    we = evals / (evals + lam)
    Yhat = evecs @ (we[:, None] * UtY)
    H_diag = (evecs ** 2) @ we
    Y_loo = Yf - (Yf - Yhat) / np.maximum(1.0 - H_diag, 1e-8)[:, None]

    # Exact in-fold LOO Pearson r per drug
    cnt = np.maximum(mask.sum(axis=0), 1)
    Y0 = np.where(mask, Yz, 0.0)
    Ya = np.where(mask, Yz - (Y0.sum(axis=0) / cnt)[None, :], 0.0)
    Yl0 = np.where(mask, Y_loo, 0.0)
    Yb = np.where(mask, Y_loo - (Yl0.sum(axis=0) / cnt)[None, :], 0.0)
    den = np.sqrt((Ya * Ya).sum(axis=0) * (Yb * Yb).sum(axis=0))
    r_loo = np.where(den > 0.0, (Ya * Yb).sum(axis=0) / np.maximum(den, 1e-12), 0.0)
    r_pos = np.clip(r_loo, 0.01, 1.0)

    # Benjamini-Hochberg FDR soft-shrunk sparse biomarker boost on LOO residuals
    R_loo = np.where(mask, Yz - Y_loo, 0.0)
    mask_f = mask.astype(np.float64)
    r_ss = np.maximum((R_loo ** 2).sum(axis=0), 1e-12)
    x_ss = np.maximum((Xtr_all ** 2).T @ mask_f, 1e-12)
    R_xy = np.clip((Xtr_all.T @ R_loo) / np.sqrt(x_ss * r_ss[None, :]), -0.9999, 0.9999)

    df = np.maximum(cnt - 2, 3)
    n_feat = Xtr_all.shape[1]
    q_fdr = 0.10
    max_k = 12
    boost_lam = 200.0
    P_add = np.zeros_like(P_base)
    for j in range(Ytr.shape[1]):
        absr = np.abs(R_xy[:, j])
        t_stat = absr * np.sqrt(df[j] / np.maximum(1.0 - absr * absr, 1e-8))
        pvals = 2.0 * student_t.sf(t_stat, df=df[j])
        order = np.argsort(pvals, kind="mergesort")
        bh_thresh = q_fdr * (np.arange(1, n_feat + 1) / float(n_feat))
        passing = np.flatnonzero(pvals[order] <= bh_thresh)
        if len(passing) == 0:
            continue
        k_pass = min(int(passing[-1]) + 1, max_k)
        idx = order[:k_pass]
        r_cut = float(absr[order[passing[-1]]]) * 0.85
        wt = np.maximum(absr[idx] - r_cut, 0.02)
        Xt_w = Xtr_all[:, idx] * wt[None, :]
        Xte_w = Xte_all[:, idx] * wt[None, :]
        reg = boost_lam * float(np.mean(wt * wt))
        coef = np.linalg.solve(Xt_w.T @ Xt_w + reg * np.eye(len(idx)), Xt_w.T @ R_loo[:, j])
        P_add[:, j] = Xte_w @ coef

    # LOO-SNR variance normalization before cross-drug smoothing
    p_sd = np.maximum(np.std(Y_loo, axis=0, keepdims=True), 0.05)
    P_n = (P_base + P_add) / p_sd

    # Protected multi-task drug-graph + Morgan fingerprint smoothing
    Yc = Yf / np.maximum(np.linalg.norm(Yf, axis=0, keepdims=True), 1e-8)
    Cy = Yc.T @ Yc
    Yln = Y_loo / np.maximum(np.linalg.norm(Y_loo, axis=0, keepdims=True), 1e-8)
    Cp = Yln.T @ Yln
    C_comb = 0.75 * Cy + 0.25 * Cp

    W_cy = (np.maximum(C_comb - 0.20, 0.0) ** 2.5) * r_pos[None, :]
    np.fill_diagonal(W_cy, 0.0)
    rs_y = W_cy.sum(axis=1, keepdims=True)
    W_cy_n = np.where(rs_y > 0.0, W_cy / np.maximum(rs_y, 1e-8), 0.0)
    has_y = (rs_y[:, 0] > 0.0).astype(np.float64)[None, :]

    fp_dot = FP @ FP.T
    fp_sum = FP.sum(axis=1)
    tanimoto = fp_dot / np.maximum(fp_sum[:, None] + fp_sum[None, :] - fp_dot, 1e-8)
    W_fp = (np.maximum(tanimoto - 0.25, 0.0) ** 2.0) * r_pos[None, :]
    np.fill_diagonal(W_fp, 0.0)
    rs_f = W_fp.sum(axis=1, keepdims=True)
    W_fp_n = np.where(rs_f > 0.0, W_fp / np.maximum(rs_f, 1e-8), 0.0)
    has_f = (rs_f[:, 0] > 0.0).astype(np.float64)[None, :]

    self_w = np.where(r_pos >= 0.30, 2.0 * r_pos, np.sqrt(r_pos))[None, :]
    damp = np.clip(1.0 - np.maximum(r_pos - 0.25, 0.0) * 1.5, 0.15, 1.0)[None, :]
    w_y = 0.54 * has_y * damp
    w_f = 0.1125 * has_f * damp
    tot = self_w + w_y + w_f
    P_smooth = (self_w * P_n + w_y * (P_n @ W_cy_n.T) + w_f * (P_n @ W_fp_n.T)) / tot

    P_out = P_smooth * sd_y[None, :] + mu_y[None, :]
    return np.clip(np.nan_to_num(P_out, nan=0.0, posinf=0.0, neginf=0.0), -1e5, 1e5)


def main() -> None:
    t0 = time.perf_counter()
    ctr = pd.read_parquet(HERE / "cells_train.parquet").set_index("cell_id")
    drugs_df = pd.read_parquet(HERE / "drugs.parquet").set_index("drug_id")
    custom = len(sys.argv) > 2
    feat_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "cells_test.parquet"
    out_path = Path(sys.argv[2]) if custom else HERE / "predictions.csv"
    cte = pd.read_parquet(feat_path).set_index("cell_id")
    y_df = pd.read_csv(HERE / "y_train.csv")

    Y = (
        y_df.pivot(index="cell_id", columns="drug_id", values="response")
        .reindex(index=ctr.index, columns=drugs_df.index)
    )
    expr_cols = [c for c in ctr.columns if c.startswith("expr_")]
    mut_cols = [c for c in ctr.columns if c.startswith("mut_")]

    Xtr_e = ctr[expr_cols].to_numpy(dtype=np.float64)
    Xtr_m = ctr[mut_cols].to_numpy(dtype=np.float64)
    Xte_e = cte[expr_cols].to_numpy(dtype=np.float64)
    Xte_m = cte[mut_cols].to_numpy(dtype=np.float64)
    Ytr = Y.to_numpy(dtype=np.float64)
    FP = drugs_df.to_numpy(dtype=np.float64)

    preds = fit_predict(Xtr_e, Xtr_m, Ytr, Xte_e, Xte_m, FP)

    P_df = pd.DataFrame(preds, index=cte.index, columns=drugs_df.index)
    long = P_df.rename_axis(index="cell_id").reset_index().melt(
        id_vars="cell_id", var_name="drug_id", value_name="prediction"
    )
    if custom:
        out = long
    else:
        sub = pd.read_csv(HERE / "sample_submission.csv")
        out = sub[["cell_id", "drug_id"]].merge(long, on=["cell_id", "drug_id"], how="left")

    assert out["prediction"].notna().all(), "NaN predictions detected"
    out.to_csv(out_path, index=False, float_format="%.5f")
    print(f"wrote {out_path} ({len(out)} rows) in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
