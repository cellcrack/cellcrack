"""CellCrack track-2-cancer: drug response of unseen cell lines.

Reduced-rank multi-output kernel ridge regression:
  * features: standardised expression + mutation columns
  * kernel: 0.7 * linear + 0.3 * centred Laplacian kernel (both trace-normalised)
  * unmeasured training pairs are imputed by an iterated rank-10 SVD of the response matrix
  * the 300 fitted drug responses are projected onto their top-30 principal directions
    (reduced-rank regression), which shares strength between drugs
Fully deterministic (no random numbers). Drug fingerprints are not used.

Usage: python train_predict.py <cells_parquet> <out_csv>
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ALPHA, RANK, IMPUTE_RANK, LAP_W, LAP_G = 1.0, 30, 10, 0.3, 0.5


def impute(Y):
    mu = np.nanmean(Y, axis=0)
    M = np.isnan(Y)
    Yc = np.where(M, 0.0, Y - mu)
    for _ in range(4):
        U, s, Vt = np.linalg.svd(Yc, full_matrices=False)
        Yc = np.where(M, (U[:, :IMPUTE_RANK] * s[:IMPUTE_RANK]) @ Vt[:IMPUTE_RANK], Yc)
    return Yc, mu


def _sqdist(U, V):
    return np.maximum((U * U).sum(1)[:, None] + (V * V).sum(1)[None, :] - 2.0 * U @ V.T, 0.0)


def kernels(A, B):
    K, Kb = A @ A.T, B @ A.T
    sc = np.trace(K) / len(K)
    K, Kb = K / sc, Kb / sc
    Daa = _sqdist(A, A)
    med = np.median(Daa)
    L = np.exp(-LAP_G * np.sqrt(Daa / med))
    Lb = np.exp(-LAP_G * np.sqrt(_sqdist(B, A) / med))
    cm, tot = L.mean(0), L.mean()
    Lb = Lb - Lb.mean(1, keepdims=True) - cm[None, :] + tot
    L = L - cm[None, :] - cm[:, None] + tot
    s2 = np.trace(L) / len(L)
    return (1 - LAP_W) * K + LAP_W * L / s2, (1 - LAP_W) * Kb + LAP_W * Lb / s2


def fit_predict(Xa, Y, Xb):
    """Xa: train cells x features, Y: train cells x drugs (NaN = unmeasured), Xb: new cells."""
    mu, sd = Xa.mean(0), Xa.std(0)
    sd[sd == 0] = 1.0
    A, B = (Xa - mu) / sd, (Xb - mu) / sd
    Yc, ym = impute(Y)
    K, Kb = kernels(A, B)
    C = np.linalg.solve(K + ALPHA * np.eye(len(K)), Yc)
    V = np.linalg.svd(K @ C, full_matrices=False)[2][:RANK].T
    return (Kb @ C) @ V @ V.T + ym


def main():
    t0 = time.perf_counter()
    ctr = pd.read_parquet(HERE / "cells_train.parquet").set_index("cell_id")
    cte = pd.read_parquet(sys.argv[1]).set_index("cell_id")
    drugs = pd.read_parquet(HERE / "drugs.parquet", columns=["drug_id"])["drug_id"]
    y = pd.read_csv(HERE / "y_train.csv")
    Y = y.pivot(index="cell_id", columns="drug_id", values="response").reindex(
        index=ctr.index, columns=drugs)
    Xa = ctr.to_numpy(np.float64)
    Xb = cte.reindex(columns=ctr.columns).to_numpy(np.float64)
    Xa = np.where(np.isnan(Xa), np.nanmean(Xa, axis=0), Xa)
    Xb = np.where(np.isnan(Xb), Xa.mean(0), Xb)
    Yv = Y.to_numpy(np.float64)
    seen = ~np.isnan(Yv).all(axis=0)                       # drugs with at least one label
    P = np.full((len(Xb), Yv.shape[1]), np.nanmean(Yv))
    P[:, seen] = fit_predict(Xa, Yv[:, seen], Xb)
    P = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    out = pd.DataFrame(P, index=cte.index, columns=Y.columns).rename_axis(
        index="cell_id").reset_index().melt(id_vars="cell_id", var_name="drug_id",
                                            value_name="prediction")
    out.to_csv(sys.argv[2], index=False, float_format="%.5f")
    print(f"wrote {sys.argv[2]} ({len(out)} rows) in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
