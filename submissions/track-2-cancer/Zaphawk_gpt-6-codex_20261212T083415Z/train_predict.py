"""CellCrack Track 2. Predict held-out cells from the supplied track data.

Derived from Zaphawk PRs #2 and #3 (MIT, CellCrack contributors, 2026).
Run in the track directory with python train_predict.py FEATURES.parquet OUT.csv.
All statistics, including output mixing and feature weights, use training rows only.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import sys
import time
from pathlib import Path
from statistics import NormalDist
from typing import Tuple

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import expit
from scipy.stats import rankdata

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

    Ktr = 0.35 * Ktr_e + 0.40 * Ktr_r + 0.25 * Ktr_a + 0.06 * Ktr_m
    Kte = 0.35 * Kte_e + 0.40 * Kte_r + 0.25 * Kte_a + 0.06 * Kte_m

    Xtr_all = np.clip(np.column_stack([tr_ez, tr_mz]), -6.0, 6.0)
    Xte_all = np.clip(np.column_stack([te_ez, te_mz]), -6.0, 6.0)
    return Ktr, Kte, Xtr_all, Xte_all


def ridge(kernel, target, penalty):
    return solve(kernel + np.diag(penalty), target, assume_a="pos")


def sparse_adjustment(kernel, cross, x, xt, response):
    """Find drug-specific associations conditional on the broad ridge fit.

    Remove three common response directions before scoring each column.
    Weight each candidate against a null effect. A second pass favors
    columns with support across several outputs. We score only the part
    of that feature not already predicted by the cell kernel.
    """
    n = len(kernel)
    _, axes = np.linalg.eigh(response.T @ response / n)
    shared = axes[:, -3:]
    residual = response - (response @ shared) @ shared.T
    residual /= residual.std(axis=0).clip(1e-8)

    precision = np.linalg.inv(kernel + 3.5 * np.eye(n))
    projected = precision @ x
    xx = (x * projected).sum(axis=0).clip(.01)[:, None]
    xy = projected.T @ residual
    yy = (residual * (precision @ residual)).mean(axis=0).clip(1e-8)
    strength = xy**2 / (xx * yy)
    odds = np.exp(np.minimum(.4 * (strength - 4**2), 30))
    slopes = xy / xx
    first = slopes * odds / (1 + odds.sum(axis=0))
    support = np.sqrt(np.abs(first)).sum(axis=1)**2
    odds *= .2 + support[:, None]
    coef = slopes * odds / (1 + odds.sum(axis=0))
    return (xt - cross @ projected) @ coef


def mixing_matrix(v, loo, fp, mu, sd):
    """Blend local drug neighbors with a regularized response covariance fit."""
    centered = loo - loo.mean(axis=0)
    norm = np.linalg.norm(v, axis=0) * np.linalg.norm(centered, axis=0)
    r = ((v * centered).sum(axis=0) / norm.clip(1e-12)).clip(.01, 1)
    similarity = .75 * np.corrcoef(v.T) + .25 * np.corrcoef(loo.T)
    dot = fp @ fp.T
    sizes = fp.sum(axis=1)
    chemical = dot / (sizes[:, None] + sizes - dot).clip(1e-8)

    def neighbors(sim, threshold, power):
        weights = (sim - threshold).clip(0)**power * r
        np.fill_diagonal(weights, 0)
        return (weights / weights.sum(axis=1, keepdims=True).clip(1e-10)).T

    protection = (1 - 1.5 * (r - .25).clip(0)).clip(.15, 1)
    graph = np.diag(np.where(r >= .30, 2*r, np.sqrt(r)))
    graph += protection * (.54 * neighbors(similarity, .2, 2.5)
                           + .1125 * neighbors(chemical, .25, 2))
    graph /= loo.std(axis=0).clip(.05)[:, None]
    graph /= graph.sum(axis=0).clip(1e-10)

    cov = np.cov((v * sd).T)
    dense = ridge(cov, cov, np.full(len(cov), 2.0)) * sd[:, None] / sd
    dense /= dense.sum(axis=0).clip(.2)
    # Give outputs with a large absolute training mean more shared signal.
    level = (np.abs(mu) - np.abs(mu).mean()) / np.abs(mu).std().clip(1e-8)
    return .55 * graph + .45 * dense - .12 * np.diag(level.clip(-1.5, 1.5))


def cell_views(expr, query, x, xt, original):
    """Learn abundance and tail weights from training cells only.

    Every kernel returns train and query rows against training columns.
    A query cell never changes the features of any other row.
    """
    n, d = expr.shape
    u = np.vstack((expr, query))
    u = np.where(np.isfinite(u), u, np.nanmedian(expr, axis=0))
    z = np.vstack((x, xt))

    def kernel(features):
        a = features - features[:n].mean(axis=0)
        return (a @ a[:n].T) / max((a[:n]**2).sum() / n, 1e-10)

    mutation = kernel(z[:, d:])
    ordinary = original - .06 * mutation
    # Reduce the influence of features dominated by a handful of extremes.
    kurt = (z[:n, :d]**4).mean(axis=0)
    smooth = kernel(z[:, :d] * np.exp(-4 * rankdata(kurt) / d))
    # A separate thresholded view preserves high-expression states.
    high = (u > 6).astype(float)
    binary = kernel(high / high[:n].std(axis=0).clip(.12))
    # Smooth taper across the most abundant features, without fixed feature IDs.
    order = rankdata(-u[:n].mean(axis=0))
    weight = expit((28 - order) / 4) * u[:n].std(axis=0)
    abundant = kernel(u * weight)
    common = .46 * ordinary + .26 * smooth + .16 * binary + .05 * mutation

    breadth = np.minimum(u / 2, 1).mean(axis=1)
    scaled = (breadth - breadth[:n].mean()) / max(breadth[:n].std(), .01)
    factor = 1 - .11 * scaled.clip(-2, 2)

    def recenter(k):
        result = factor[:, None] * k * factor[:n]
        result -= result[:n].mean(axis=0)
        result -= result.mean(axis=1, keepdims=True)
        return result

    return recenter(common + .12 * abundant), recenter(common + .12 * ordinary)


def sharpen(mix, v):
    """Shift part of the neighbor weight toward close training-response matches."""
    corr = np.corrcoef(v.T)
    np.fill_diagonal(corr, 0)
    near = corr.clip(0)**8
    near /= near.sum(axis=0).clip(1e-10)
    other = mix.copy()
    np.fill_diagonal(other, 0)
    return mix + .30 * (near * other.sum(axis=0) - other) - .10 * np.eye(len(mix))


def fit_predict(Xtr_expr, Xtr_mut, Ytr, Xte_expr, Xte_mut, FP, *, ablate=False):
    mu = np.nanmean(Ytr, axis=0)
    sd = np.nanstd(Ytr, axis=0).clip(1e-8)
    z = (Ytr - mu) / sd
    v = _svd_impute(z, np.isfinite(z))
    v -= v.mean(axis=0)
    k, cross, x, xt = _build_multiview_kernels(Xtr_expr, Xtr_mut, Xte_expr, Xte_mut)
    full, ordinary = cell_views(Xtr_expr, Xte_expr, x, xt, np.vstack((k, cross)))
    n = len(v)
    penalty = 1.5 * np.sqrt((v*v).mean(axis=1).clip(.25, 4))

    def predict(view):
        train, test = view[:n], view[n:]
        precision = np.linalg.inv(train + 1.5 * np.eye(n))
        loo = v - (precision @ v) / precision.diagonal()[:, None]
        mix = mixing_matrix(v, loo, FP, mu, sd)
        broad = test @ ridge(train, v, penalty)
        sparse = sparse_adjustment(train, test, x, xt, v)
        raw = broad + 1.55 * sparse
        return raw @ sharpen(mix, v) * sd + mu, raw @ mix * sd + mu

    candidate, original_mix = predict(full)
    if ablate:
        return {"without_abundance": predict(ordinary)[0],
                "original_mix": original_mix, "candidate": candidate}
    return candidate


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python train_predict.py FEATURES.parquet OUT.csv")
    start = time.perf_counter()
    train = pd.read_parquet(HERE / "cells_train.parquet").set_index("cell_id")
    test = pd.read_parquet(sys.argv[1]).set_index("cell_id")
    drugs = pd.read_parquet(HERE / "drugs.parquet").set_index("drug_id")
    pairs = pd.read_csv(HERE / "y_train.csv")
    y = pairs.pivot(index="cell_id", columns="drug_id", values="response")
    y = y.reindex(index=train.index, columns=drugs.index).to_numpy(float)
    expr = train.columns[train.columns.str.startswith("expr_")]
    mut = train.columns[train.columns.str.startswith("mut_")]
    p = fit_predict(train[expr].to_numpy(float), train[mut].to_numpy(float), y,
                    test[expr].to_numpy(float), test[mut].to_numpy(float), drugs.to_numpy(float))
    if not np.isfinite(p).all():
        raise ValueError("Non-finite prediction")
    out = pd.DataFrame(p, index=test.index, columns=drugs.index)
    rows = out.reset_index().melt(id_vars="cell_id", var_name="drug_id", value_name="prediction")
    rows.to_csv(sys.argv[2], index=False, float_format="%.7f")
    print(f"Wrote {len(rows)} predictions in {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
