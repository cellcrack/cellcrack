"""Track 2 (Cancer Drug Response) - Team Gemini (Gemini 4 Neon).

Method:
  1. Standardized multi-output linear kernel ridge regression (dual form, exact eigendecomposition)
     on all 2,107 gene expression + hotspot/damaging mutation features, with deterministic
     low-rank SVD imputation (rank=8, shrink=3.0) of the ~3% missing drug responses.
  2. Exact closed-form Leave-One-Out (LOO) residuals on the training cell lines, followed by
     per-drug correlation-weighted sparse Ridge boosting on top residual-correlated biomarkers
     (|r| > 0.22, up to 20 features per drug) to capture sharp targeted-therapy biomarkers
     (e.g. BRAF/EGFR/TP53/MDM2/BCL2) without inflating variance on non-targeted drugs.
  3. Multi-task drug-graph smoothing combining:
     - Empirical drug-drug response correlation (75%) + LOO-prediction correlation (25%)
     - Morgan fingerprint Tanimoto chemical similarity (from drugs.parquet)
     weighted by each neighbor drug's LOO reliability (Pearson r) and adaptive self-weight.

CLI contract:
  python train_predict.py <features_file> <out_csv>
    Writes cell_id,drug_id,prediction for EVERY cell in <features_file> x EVERY drug in drugs.parquet.
  python train_predict.py
    Runs on cells_test.parquet and writes sample_submission.csv pairs to predictions.csv.
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def fast_svd_impute(Yz: np.ndarray, mask: np.ndarray, rank: int = 8, n_iter: int = 8, shrink: float = 3.0) -> np.ndarray:
    """Deterministic low-rank soft-thresholded SVD imputation via subspace iteration."""
    Yfill = np.where(mask, Yz, 0.0)
    _, d = Yfill.shape
    rng = np.random.default_rng(42)
    Q = rng.standard_normal((d, min(rank + 6, d)))
    Q, _ = np.linalg.qr(Q)
    for _ in range(n_iter):
        for _ in range(2):
            Z = Yfill @ Q
            Z, _ = np.linalg.qr(Z)
            Q = Yfill.T @ Z
            Q, _ = np.linalg.qr(Q)
        B = Z.T @ Yfill
        ub, s, vt = np.linalg.svd(B, full_matrices=False)
        s_use = np.maximum(s[:rank] - shrink, 0.0)
        recon = ((Z @ ub[:, :rank]) * s_use) @ vt[:rank, :]
        Yfill = np.where(mask, Yz, recon)
    return Yfill


def fit_predict(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, FP: np.ndarray) -> np.ndarray:
    """Fit full multi-task KRR + LOO-residual sparse booster + drug-graph smoothing and predict."""
    # 1. Standardize cell features using training statistics (safely fill any NaN in test)
    mu_x = np.nanmean(Xtr, axis=0)
    mu_x = np.where(np.isfinite(mu_x), mu_x, 0.0)
    Xtr_c = np.where(np.isfinite(Xtr), Xtr, mu_x[None, :])
    Xte_c = np.where(np.isfinite(Xte), Xte, mu_x[None, :])
    sd_x = Xtr_c.std(axis=0)
    sd_x = np.where(sd_x > 1e-12, sd_x, 1.0)
    Xtr_s = (Xtr_c - mu_x) / sd_x
    Xte_s = (Xte_c - mu_x) / sd_x

    # 2. Per-drug target standardization + deterministic SVD imputation of missing entries
    mu_y = np.nanmean(Ytr, axis=0)
    sd_y = np.nanstd(Ytr, axis=0)
    sd_y = np.where(sd_y > 1e-12, sd_y, 1.0)
    Yz = (Ytr - mu_y) / sd_y
    mask = ~np.isnan(Yz)
    Yf = fast_svd_impute(Yz, mask, rank=8, n_iter=8, shrink=3.0)
    Yf = Yf - Yf.mean(axis=0, keepdims=True)

    # 3. Dual linear KRR via eigendecomposition + exact closed-form LOO predictions
    n, D = Yf.shape
    Ktr = Xtr_s @ Xtr_s.T
    Kte = Xte_s @ Xtr_s.T
    evals, evecs = np.linalg.eigh(Ktr)
    evals = np.maximum(evals, 0.0)
    scale = float(np.trace(Ktr)) / n
    lam = 2.0 * scale

    UtY = evecs.T @ Yf
    P_base = (Kte @ evecs) @ ((1.0 / (evals + lam))[:, None] * UtY)

    we = evals / (evals + lam)
    Yhat = evecs @ (we[:, None] * UtY)
    S_diag = (evecs ** 2) @ we
    Yloo = Yf - (Yf - Yhat) / np.maximum(1.0 - S_diag, 1e-8)[:, None]

    # 4. Per-drug LOO Pearson r (reliability / SNR)
    cnt = np.maximum(mask.sum(axis=0), 1)
    Y0 = np.where(mask, Yz, 0.0)
    Ya = np.where(mask, Yz - (Y0.sum(axis=0) / cnt)[None, :], 0.0)
    Yl0 = np.where(mask, Yloo, 0.0)
    Yb = np.where(mask, Yloo - (Yl0.sum(axis=0) / cnt)[None, :], 0.0)
    den = np.sqrt((Ya * Ya).sum(axis=0) * (Yb * Yb).sum(axis=0))
    r_loo = np.where(den > 0.0, (Ya * Yb).sum(axis=0) / np.where(den > 0.0, den, 1.0), 0.0)
    r_pos = np.clip(r_loo, 0.01, 1.0)

    # 5. Targeted LOO-residual sparse Ridge booster (top biomarker genes & mutations per drug)
    R_loo = np.where(mask, Yz - Yloo, 0.0)
    R_sd = np.sqrt((R_loo ** 2).sum(axis=0) / cnt)
    R_xy = (Xtr_s.T @ R_loo) / (cnt[None, :] * np.maximum(R_sd[None, :], 1e-8))

    P_add = np.zeros_like(P_base)
    boost_tau = 0.22
    boost_k = 20
    boost_lam = 150.0
    for j in range(D):
        absr = np.abs(R_xy[:, j])
        idx = np.flatnonzero(absr > boost_tau)
        if len(idx) == 0:
            continue
        if len(idx) > boost_k:
            order = np.argsort(absr[idx], kind="mergesort")[-boost_k:]
            idx = idx[order]
        wt = absr[idx] - boost_tau + 0.05
        Xt_w = Xtr_s[:, idx] * wt[None, :]
        Xv_w = Xte_s[:, idx] * wt[None, :]
        reg = boost_lam * float(np.mean(wt ** 2))
        coef = np.linalg.solve(Xt_w.T @ Xt_w + reg * np.eye(len(idx)), Xt_w.T @ R_loo[:, j])
        P_add[:, j] = Xv_w @ coef

    # 6. Scale-normalize predictions using training LOO std (zero test leakage)
    p_sd = np.maximum(np.std(Yloo, axis=0, keepdims=True), 0.05)
    P_n = (P_base + P_add) / p_sd

    # 7. Multi-task drug-graph smoothing (empirical Y corr + LOO pred corr + Morgan FP Tanimoto)
    Yc = Yf / np.maximum(np.linalg.norm(Yf, axis=0, keepdims=True), 1e-8)
    Cy = Yc.T @ Yc
    Yln = Yloo / np.maximum(np.linalg.norm(Yloo, axis=0, keepdims=True), 1e-8)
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

    self_w = (r_pos ** 0.5)[None, :]
    w_y = 1.2 * 0.45 * has_y
    w_f = 0.25 * 0.45 * has_f
    tot = self_w + w_y + w_f

    P_smooth = (self_w * P_n + w_y * (P_n @ W_cy_n.T) + w_f * (P_n @ W_fp_n.T)) / tot

    # Map back to approximate original response scale (preserves exact per-drug Pearson r!)
    P_out = P_smooth * sd_y[None, :] + mu_y[None, :]
    return np.clip(np.nan_to_num(P_out, nan=0.0, posinf=0.0, neginf=0.0), -1e5, 1e5)


def main():
    t0 = time.perf_counter()
    ctr = pd.read_parquet(HERE / "cells_train.parquet").set_index("cell_id")
    drugs = pd.read_parquet(HERE / "drugs.parquet").set_index("drug_id")
    custom = len(sys.argv) > 2
    feat_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "cells_test.parquet"
    out_path = Path(sys.argv[2]) if custom else HERE / "predictions.csv"
    cte = pd.read_parquet(feat_path).set_index("cell_id")
    y = pd.read_csv(HERE / "y_train.csv")

    Y = y.pivot(index="cell_id", columns="drug_id", values="response").reindex(
        index=ctr.index, columns=drugs.index
    )

    Xtr = ctr.to_numpy(dtype=np.float64)
    Xte = cte.reindex(columns=ctr.columns).to_numpy(dtype=np.float64)
    Ytr = Y.to_numpy(dtype=np.float64)
    FP = drugs.to_numpy(dtype=np.float64)

    preds = fit_predict(Xtr, Ytr, Xte, FP)

    P_df = pd.DataFrame(preds, index=cte.index, columns=drugs.index)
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
