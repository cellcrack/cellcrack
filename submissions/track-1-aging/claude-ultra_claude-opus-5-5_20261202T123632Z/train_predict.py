"""CellCrack track-1-aging: short-horizon mortality risk.

Ensemble of two Cox proportional-hazards models, both fitted with follow-up
administratively censored at 84 months (the test cohort has short follow-up):
  1. gradient-boosted trees (LightGBM, custom Cox partial-likelihood objective)
  2. ridge-penalised linear Cox on log/standardised features with squares,
     age- and sex-interactions (L-BFGS)
Scores are standardised with training-set statistics and averaged.

Usage: python train_predict.py <features_file> <out_csv>
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn  # noqa: F401  (import before lightgbm on Windows)
import lightgbm as lgb
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
HORIZON = 84.0
SKEW = ["alp_u_l", "alt_u_l", "ast_u_l", "bun_mg_dl", "creatinine_mg_dl", "glucose_mg_dl",
        "bilirubin_mg_dl", "triglycerides_mg_dl", "ggt_u_l", "ldh_u_l", "crp_mg_l", "wbc_k_ul",
        "rdw_pct", "hba1c_pct", "platelets_k_ul", "bmi", "iron_ug_dl", "hdl_mg_dl"]


def _cox_struct(t, e):
    order = np.argsort(-t, kind="stable")
    ts, es = t[order], e[order].astype(float)
    last = np.searchsorted(-ts, -ts, side="right") - 1    # end of the risk set (ties included)
    first = np.searchsorted(-ts, -ts, side="left")
    return order, es, first, last


def make_cox_objective(t, e):
    order, es, first, last = _cox_struct(t, e)
    n = len(t)

    def obj(f, _ds=None):
        fs = f[order]
        ex = np.exp(fs - fs.max())
        S = np.cumsum(ex)[last]
        A = np.cumsum((es / S)[::-1])[::-1][first]
        B = np.cumsum((es / (S * S))[::-1])[::-1][first]
        g = np.empty(n)
        h = np.empty(n)
        g[order] = -(es - ex * A)
        h[order] = np.maximum(ex * A - ex * ex * B, 1e-9)
        return g, h
    return obj


def fit_gbm(Xa, t, e, Xb, seeds=(0,)):
    out_a, out_b = np.zeros(len(Xa)), np.zeros(len(Xb))
    for s in seeds:
        params = dict(objective=make_cox_objective(t, e), learning_rate=0.03, num_leaves=8,
                      min_child_samples=100, subsample=0.7, subsample_freq=1,
                      colsample_bytree=0.5, reg_lambda=5.0, verbose=-1, num_threads=2,
                      seed=s, deterministic=True, force_row_wise=True)
        m = lgb.train(params, lgb.Dataset(Xa, label=e.astype(float)), 400)
        out_a += m.predict(Xa)
        out_b += m.predict(Xb)
    return out_a, out_b


def _log_skew(df, feats):
    Z = df[feats].astype(float).copy()
    for c in SKEW:
        Z[c] = np.log(np.clip(Z[c], 1e-2, None))
    return Z


def _design(df, feats, ref):
    Z = _log_skew(df, feats)
    miss = Z["crp_mg_l"].isna().astype(float)
    Z = ((Z.fillna(ref["med"]) - ref["mu"]) / ref["sd"]).clip(-5, 5)
    sq = (Z.drop(columns=["sex"]) ** 2).add_suffix("_sq")
    ia = Z.drop(columns=["age"]).mul(Z["age"], axis=0).add_suffix("_xage")
    isx = Z.drop(columns=["sex", "age"]).mul(Z["sex"], axis=0).add_suffix("_xsex")
    Z["crp_miss"] = miss
    return pd.concat([Z, sq, ia, isx], axis=1).to_numpy(np.float64)


def fit_linear(Xa, t, e, Xb, feats, l2=1e-3):
    Z = _log_skew(Xa, feats)
    med = Z.median()
    Z = Z.fillna(med)
    ref = dict(med=med, mu=Z.mean(), sd=Z.std().replace(0, 1.0))
    A, B = _design(Xa, feats, ref), _design(Xb, feats, ref)
    order, es, first, last = _cox_struct(t, e)
    As, n = A[order], len(t)

    def fg(w):
        f = As @ w
        m = f.max()
        ex = np.exp(f - m)
        S = np.cumsum(ex)[last]
        loss = -(es * (f - m - np.log(S))).sum() / n + l2 * (w @ w)
        Ac = np.cumsum((es / S)[::-1])[::-1][first]
        return loss, As.T @ (-(es - ex * Ac)) / n + 2 * l2 * w

    w = minimize(fg, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=300)).x
    return A @ w, B @ w


def fit_predict(train, test):
    feats = [c for c in train.columns if c not in ("row_id", "time_months", "event")]
    test = test.reindex(columns=["row_id"] + feats)
    t = train["time_months"].to_numpy(float)
    e = train["event"].to_numpy(int)
    ev = ((e == 1) & (t <= HORIZON)).astype(int)
    tt = np.minimum(t, HORIZON)
    Xa, Xb = train[feats].astype(float), test[feats].astype(float)
    ga, gb = fit_gbm(Xa, tt, ev, Xb)
    la, lb = fit_linear(Xa, tt, ev, Xb, feats)
    risk = (gb - ga.mean()) / ga.std() + (lb - la.mean()) / la.std()
    return np.nan_to_num(risk, nan=0.0, posinf=50.0, neginf=-50.0)


def main():
    t0 = time.perf_counter()
    train = pd.read_csv(HERE / "train.csv")
    test = pd.read_csv(sys.argv[1])
    risk = fit_predict(train, test)
    pd.DataFrame({"row_id": test["row_id"], "risk": risk}).to_csv(
        sys.argv[2], index=False, float_format="%.6f")
    print(f"wrote {sys.argv[2]} ({len(test)} rows) in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
