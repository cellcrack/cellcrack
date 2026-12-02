"""Track 2 baseline: per-drug ridge regression on cell-line expression + mutation features.

One multi-output ridge (dual / kernel form) predicts all drugs at once for unseen cell lines.
Drug fingerprints (drugs.parquet) are not used here; they are there for pan-drug models.

Run:  python baseline.py      -> writes predictions.csv (cell_id,drug_id,prediction)
      python baseline.py <cells.parquet> <out.csv>   (same model, all cell x drug pairs)
Needs numpy + pandas + pyarrow. Runs in a few seconds on a laptop CPU.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ALPHAS = [0.1, 0.3, 1.0, 3.0, 10.0]   # ridge strength, relative to mean kernel diagonal


def ridge_fit_predict(Xtr, Ytr, Xte, alpha):
    """Dual ridge. Ytr may hold NaN (unmeasured pairs): they are filled with the drug mean."""
    mu = np.nanmean(Ytr, axis=0)
    Yc = np.where(np.isnan(Ytr), 0.0, Ytr - mu)
    K = Xtr @ Xtr.T
    lam = alpha * np.trace(K) / len(K)
    coef = np.linalg.solve(K + lam * np.eye(len(K)), Yc)
    return (Xte @ Xtr.T) @ coef + mu


def mean_per_drug_pearson(Y, P):
    rs = []
    for j in range(Y.shape[1]):
        m = ~np.isnan(Y[:, j])
        a, b = Y[m, j] - Y[m, j].mean(), P[m, j] - P[m, j].mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        rs.append((a * b).sum() / den if den > 0 else 0.0)
    return float(np.mean(rs))


def main():
    t0 = time.perf_counter()
    ctr = pd.read_parquet(HERE / "cells_train.parquet").set_index("cell_id")
    custom = len(sys.argv) > 2
    out_path = Path(sys.argv[2]) if custom else HERE / "predictions.csv"
    cte = pd.read_parquet(sys.argv[1] if custom else HERE / "cells_test.parquet").set_index("cell_id")
    y = pd.read_csv(HERE / "y_train.csv")
    sub = pd.read_csv(HERE / "sample_submission.csv")
    Y = y.pivot(index="cell_id", columns="drug_id", values="response").reindex(ctr.index)

    mu, sd = ctr.mean(), ctr.std().replace(0, 1.0)
    Xtr = ((ctr - mu) / sd).to_numpy(np.float64)
    Xte = ((cte[ctr.columns] - mu) / sd).to_numpy(np.float64)
    Yv = Y.to_numpy(np.float64)

    # 5-fold cross-validation over train cell lines to pick alpha
    folds = np.random.default_rng(0).permutation(len(Xtr)) % 5
    cv = {}
    for a in ALPHAS:
        P = np.zeros_like(Yv)
        for f in range(5):
            P[folds == f] = ridge_fit_predict(Xtr[folds != f], Yv[folds != f], Xtr[folds == f], a)
        cv[a] = mean_per_drug_pearson(Yv, P)
    best = max(cv, key=cv.get)

    P = pd.DataFrame(ridge_fit_predict(Xtr, Yv, Xte, best), index=cte.index, columns=Y.columns)
    long = P.rename_axis(index="cell_id").reset_index().melt(
        id_vars="cell_id", var_name="drug_id", value_name="prediction")
    out = long if custom else sub[["cell_id", "drug_id"]].merge(long, on=["cell_id", "drug_id"], how="left")
    assert out["prediction"].notna().all()
    out.to_csv(out_path, index=False, float_format="%.5f")
    print("5-fold CV mean per-drug Pearson r by alpha:", {a: round(r, 4) for a, r in cv.items()})
    print(f"local CV mean per-drug Pearson r: {cv[best]:.4f} (alpha={best})")
    print(f"wrote {out_path.name} ({len(out)} rows) in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
