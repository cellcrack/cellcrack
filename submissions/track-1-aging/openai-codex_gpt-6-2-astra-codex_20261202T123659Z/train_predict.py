"""Short-horizon mortality ranking with penalized additive proportional hazards."""
import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import cholesky, solve_triangular
import sklearn
import lightgbm as lgb

HERE = Path(__file__).resolve().parent


def measurements(frame):
    x = frame.drop(columns=["time_months", "event", "row_id"], errors="ignore").copy()
    age = x.age.round()
    sex = x.sex.round()
    x["age"] = age
    x["sex"] = sex
    x["oldest"] = (age >= 80).astype(float)
    x["missing_count"] = x.isna().sum(axis=1)
    x["blood_pressure_missing"] = x.sbp_mmhg.isna().astype(float)
    x["body_missing"] = x.weight_kg.isna().astype(float)
    x["lab_missing"] = x.albumin_g_dl.isna().astype(float)
    x["absolute_lymph"] = x.wbc_k_ul * x.lymphocyte_pct / 100
    x["absolute_neut"] = x.wbc_k_ul * x.neutrophil_pct / 100
    x["absolute_mono"] = x.wbc_k_ul * x.monocyte_pct / 100
    x["pulse_pressure"] = x.sbp_mmhg - x.dbp_mmhg
    x["ast_alt"] = x.ast_u_l / x.alt_u_l.clip(lower=2)
    x["fib4"] = age * x.ast_u_l / (x.platelets_k_ul.clip(lower=4) * np.sqrt(x.alt_u_l.clip(lower=2)))
    x["waist_height"] = x.waist_cm / x.height_cm
    x["bun_creat"] = x.bun_mg_dl / x.creatinine_mg_dl.clip(lower=.15)
    x["corrected_calcium"] = x.calcium_mg_dl + .8 * (4 - x.albumin_g_dl)
    x["anion_gap"] = x.sodium_mmol_l - x.chloride_mmol_l - x.bicarbonate_mmol_l
    x["hemoglobin_adj"] = x.hemoglobin_g_dl + 1.4 * (sex - 1)
    return x


def spline_design(train, test):
    # Each term rises linearly between adjacent knots and is constant outside.
    # This encodes both U-shaped associations and bounded tail extrapolation.
    blocks = []
    positions = {}
    offset = 0
    both = pd.concat([train, test], ignore_index=True)
    for col in train:
        values = both[col].to_numpy(dtype=float)
        observed = values[:len(train)]
        observed = observed[np.isfinite(observed)]
        if not len(observed):
            continue
        knots = np.unique(np.quantile(observed, [.002, .03, .15, .5, .85, .97, .998]))
        if col == "age":
            knots = np.array([20, 35, 50, 65, 75, 80])
        if len(knots) < 2:
            if observed.min() == observed.max():
                continue
            knots = np.array([observed.min(), observed.max()])
        clean = np.where(np.isfinite(values), values, np.median(observed))
        ramps = np.clip((clean[:, None] - knots[:-1]) / np.diff(knots), 0, 1)
        blocks.append(ramps.astype(np.float32))
        positions[col] = range(offset, offset + ramps.shape[1])
        offset += ramps.shape[1]
    design = np.ascontiguousarray(np.column_stack(blocks))
    design -= design[:len(train)].mean(axis=0)
    return design[:len(train)], design[len(train):], positions


def add_interactions(train, test, x, z, positions):
    columns = ["creatinine_mg_dl", "albumin_g_dl", "rdw_pct", "glucose_mg_dl", "pulse_bpm",
               "sbp_mmhg", "bmi", "hemoglobin_adj", "hba1c_pct", "bun_mg_dl", "mcv_fl",
               "waist_height", "absolute_lymph", "alt_u_l", "ggt_u_l", "crp_mg_l",
               "missing_count", "blood_pressure_missing", "sex", "oldest"]
    selected = [index for name in columns for index in positions.get(name, ())]

    def extend(frame, main, splines):
        age = np.clip((frame.age.fillna(52).to_numpy() - 60) / 20, -1.7, 1)
        sex = frame.sex.fillna(1.5).to_numpy() - 1.5
        return np.ascontiguousarray(np.column_stack([main, age[:, None] * splines,
                                                     sex[:, None] * splines]), dtype=np.float64)

    return extend(train, x, x[:, selected]), extend(test, z, z[:, selected])


def fit_hazard(x, duration, event, decay=65, penalty=20):
    times = np.asarray(duration, dtype=int)
    event_weight = np.asarray(event) * np.exp(-times / decay)
    deaths = np.bincount(times, weights=event_weight)
    # The covariance at observed failures approximates Cox information. Using it
    # to scale the optimization coordinates saves repeated full-data passes.
    sample = np.random.default_rng(44).choice(len(x), size=1800, replace=True,
                                               p=event_weight / event_weight.sum())
    centered = x[sample]
    centered -= centered.mean(axis=0)
    info = (event_weight.sum() / len(sample)) * (centered.T @ centered)
    info.flat[::len(info) + 1] += penalty
    factor = cholesky(info, lower=True, check_finite=False)

    def components(beta):
        linear = x @ beta
        risk = np.exp(np.clip(linear, -25, 25))
        risk_sum = np.bincount(times, weights=risk)[::-1].cumsum()[::-1]
        exposure = np.cumsum(deaths / np.maximum(risk_sum, 1e-12))[times]
        return linear, risk_sum, risk * exposure

    def coefficients(parameter):
        return solve_triangular(factor.T, parameter, lower=False, check_finite=False)

    def objective(parameter):
        beta = coefficients(parameter)
        linear, risk_sum, expected = components(beta)
        loss = deaths @ np.log(np.maximum(risk_sum, 1e-12)) - event_weight @ linear
        gradient = x.T @ (expected - event_weight)
        gradient = solve_triangular(factor, gradient + penalty * beta, lower=True, check_finite=False)
        return loss + .5 * penalty * (beta @ beta), gradient

    result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 45, "ftol": 1e-11})
    beta = coefficients(result.x)
    linear, risk_sum, expected = components(beta)
    exposure = np.cumsum(deaths / np.maximum(risk_sum, 1e-12))[times]
    return beta, exposure, event_weight


def tree_prediction(train, test, exposure, deaths, offset):
    weights = np.maximum(exposure * np.exp(offset), 1e-7)
    data = lgb.Dataset(train, label=deaths / weights, weight=weights, free_raw_data=True)
    model = lgb.train(dict(objective="poisson", learning_rate=.07, num_leaves=12,
                           min_data_in_leaf=90, lambda_l2=3, feature_fraction=.85,
                           verbosity=-1, deterministic=True, force_col_wise=True, num_threads=1,
                           seed=71, max_bin=63), data, num_boost_round=160)
    return model.predict(test, raw_score=True, num_threads=1)


def predict(train, test):
    a = measurements(train)
    b = measurements(test).reindex(columns=a.columns)
    x, z, positions = spline_design(a, b)
    x, z = add_interactions(a, b, x, z, positions)
    beta, exposure, deaths = fit_hazard(x, train.time_months, train.event)
    return z @ beta + tree_prediction(a, b, exposure, deaths, x @ beta)


if __name__ == "__main__":
    train_data = pd.read_csv(HERE / "train.csv")
    features = pd.read_csv(sys.argv[1])
    pd.DataFrame({"row_id": features.row_id, "risk": predict(train_data, features)}).to_csv(sys.argv[2], index=False)
    print(f"{len(features)} predictions, {time.process_time():.3f} CPU seconds")
