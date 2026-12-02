"""Track 1 (Human Aging & Mortality) - Team Gemini (Gemini 4 Neon).

Method:
  1. Clinical domain feature engineering (169 features, strictly row-wise, zero leakage):
     - Levine PhenoAge (CRP-free & smooth CRP-filled) and biological age acceleration
     - CKD-EPI 2021 eGFR, BUN/creatinine, osmolality, anion gap, electrolyte deviations
     - Liver/metabolic indices: FIB-4, APRI, AST/ALT, TyG, glycemic gap, albumin ratios
     - Hematology/inflammation: NLR, PLR, LMR, SII, SIRI, RAR (RDW/Albumin), HRR, PNI, GNRI
     - Cardiovascular/anthropometric: pulse pressure, MAP, shock index, ABSI, BRI, sarcopenia proxies
     - Physical-exam frailty missingness flags (excluding survey-wave CRP missingness) & age/sex interactions
  2. Diverse multi-horizon survival ensemble (standardized by training prediction scale, zero test leakage):
     - 35% Penalized Breslow Cox PH with Cubic B-Splines (exponential short-horizon weighting tau=60m)
     - 15% Penalized Breslow Cox PH with Cubic B-Splines (full follow-up horizon)
     - 25% LightGBM Poisson Exponential Survival (H=60m, centered log-exposure offset)
     - 15% LightGBM Extra-Trees Poisson Exponential Survival (full horizon, randomized splits)
     - 10% LightGBM Binary Mortality Classifier (48-month short-term horizon)

CLI contract:
  python train_predict.py <features_file> <out_csv>
  python train_predict.py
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
import sklearn  # Must precede lightgbm on Windows
from sklearn.preprocessing import SplineTransformer, StandardScaler
from scipy.optimize import minimize
import lightgbm as lgb

HERE = Path(__file__).resolve().parent

RAW_FEATURES = [
    "age", "sex",
    "albumin_g_dl", "alp_u_l", "alt_u_l", "ast_u_l", "bun_mg_dl", "creatinine_mg_dl",
    "glucose_mg_dl", "bilirubin_mg_dl", "calcium_mg_dl", "triglycerides_mg_dl",
    "uric_acid_mg_dl", "sodium_mmol_l", "potassium_mmol_l", "chloride_mmol_l",
    "bicarbonate_mmol_l", "phosphorus_mg_dl", "total_protein_g_dl", "globulin_g_dl",
    "ggt_u_l", "ldh_u_l", "iron_ug_dl", "hba1c_pct", "total_chol_mg_dl", "hdl_mg_dl",
    "crp_mg_l",
    "wbc_k_ul", "lymphocyte_pct", "monocyte_pct", "neutrophil_pct", "eosinophil_pct",
    "rbc_m_ul", "hemoglobin_g_dl", "hematocrit_pct", "mcv_fl", "mch_pg", "rdw_pct",
    "platelets_k_ul", "mpv_fl",
    "bmi", "waist_cm", "height_cm", "weight_kg", "pulse_bpm", "sbp_mmhg", "dbp_mmhg",
]

EXAM_MISS_COLS = ["waist_cm", "bmi", "height_cm", "weight_kg", "sbp_mmhg", "dbp_mmhg", "pulse_bpm"]

SKEWED_COLS = [
    "crp_mg_l", "ggt_u_l", "alp_u_l", "alt_u_l", "ast_u_l", "triglycerides_mg_dl",
    "bilirubin_mg_dl", "bun_mg_dl", "creatinine_mg_dl", "glucose_mg_dl", "hba1c_pct",
    "wbc_k_ul", "ldh_u_l", "iron_ug_dl",
]

SPLINE_COLS = [
    "age", "albumin_g_dl", "rdw_pct", "bmi", "waist_cm", "egfr_ckdepi2021",
    "log_bun_mg_dl", "log_creatinine_mg_dl", "hemoglobin_g_dl", "log_wbc_k_ul",
    "lymphocyte_pct", "neutrophil_pct", "platelets_k_ul", "sbp_mmhg", "dbp_mmhg",
    "pulse_bpm", "log_glucose_mg_dl", "log_hba1c_pct", "total_chol_mg_dl", "hdl_mg_dl",
    "log_crp_mg_l", "log_ggt_u_l", "log_alp_u_l", "log_ldh_u_l", "sodium_mmol_l",
    "potassium_mmol_l", "bicarbonate_mmol_l", "absi", "rar", "log_nlr",
]


def _pos(s: pd.Series, floor: float) -> np.ndarray:
    arr = s.to_numpy(dtype=np.float64, copy=False)
    return np.where(np.isnan(arr), np.nan, np.maximum(arr, floor))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly row-wise clinical & physiological feature engineering (handles arbitrary NaNs & jitter)."""
    out = {}
    for c in RAW_FEATURES:
        out[c] = df[c].to_numpy(dtype=np.float64, copy=True)

    age = out["age"]
    sex_male = np.where(np.isnan(out["sex"]), 0.5, (out["sex"] < 1.5).astype(np.float64))
    out["sex_male"] = sex_male
    out["is_age80"] = np.where(np.isnan(age), 0.0, (age >= 79.5).astype(np.float64))
    out["age_sq"] = (age - 50.0) ** 2 / 100.0

    alb = _pos(df["albumin_g_dl"], 0.5)
    alp = _pos(df["alp_u_l"], 5.0)
    alt = _pos(df["alt_u_l"], 1.0)
    ast = _pos(df["ast_u_l"], 1.0)
    bun = _pos(df["bun_mg_dl"], 1.0)
    creat = _pos(df["creatinine_mg_dl"], 0.15)
    gluc = _pos(df["glucose_mg_dl"], 25.0)
    ca = _pos(df["calcium_mg_dl"], 5.0)
    tg = _pos(df["triglycerides_mg_dl"], 10.0)
    uric = _pos(df["uric_acid_mg_dl"], 0.5)
    na = _pos(df["sodium_mmol_l"], 110.0)
    k = _pos(df["potassium_mmol_l"], 1.5)
    cl = _pos(df["chloride_mmol_l"], 70.0)
    hco3 = _pos(df["bicarbonate_mmol_l"], 8.0)
    phos = _pos(df["phosphorus_mg_dl"], 0.5)
    glob = _pos(df["globulin_g_dl"], 0.5)
    ggt = _pos(df["ggt_u_l"], 1.0)
    ldh = _pos(df["ldh_u_l"], 20.0)
    iron = _pos(df["iron_ug_dl"], 5.0)
    hba1c = _pos(df["hba1c_pct"], 2.5)
    tchol = _pos(df["total_chol_mg_dl"], 50.0)
    hdl = _pos(df["hdl_mg_dl"], 10.0)
    crp = _pos(df["crp_mg_l"], 0.05)

    wbc = _pos(df["wbc_k_ul"], 0.5)
    lymph_pct = _pos(df["lymphocyte_pct"], 0.5)
    mono_pct = _pos(df["monocyte_pct"], 0.2)
    neut_pct = _pos(df["neutrophil_pct"], 1.0)
    eos_pct = _pos(df["eosinophil_pct"], 0.0)
    hgb = _pos(df["hemoglobin_g_dl"], 4.0)
    hct = _pos(df["hematocrit_pct"], 12.0)
    mcv = _pos(df["mcv_fl"], 50.0)
    rdw = _pos(df["rdw_pct"], 8.0)
    plt_ = _pos(df["platelets_k_ul"], 10.0)

    bmi = _pos(df["bmi"], 10.0)
    waist = _pos(df["waist_cm"], 40.0)
    height = _pos(df["height_cm"], 100.0)
    weight = _pos(df["weight_kg"], 25.0)
    pulse = _pos(df["pulse_bpm"], 30.0)
    sbp = _pos(df["sbp_mmhg"], 50.0)
    dbp = _pos(df["dbp_mmhg"], 20.0)

    # 1. Physical exam frailty missingness (excluding survey-wave CRP missingness)
    n_exam_miss = np.zeros(len(df), dtype=np.float64)
    for c in EXAM_MISS_COLS:
        m = df[c].isna().to_numpy(dtype=np.float64)
        out[f"miss_{c}"] = m
        n_exam_miss += m
    out["n_exam_miss"] = n_exam_miss
    out["miss_anthro_cnt"] = out["miss_waist_cm"] + out["miss_bmi"] + out["miss_height_cm"] + out["miss_weight_kg"]
    out["miss_bp_cnt"] = out["miss_sbp_mmhg"] + out["miss_dbp_mmhg"] + out["miss_pulse_bpm"]
    out["age_x_anthro_miss"] = np.maximum(0.0, np.where(np.isnan(age), 50.0, age) - 50.0) * (out["miss_anthro_cnt"] > 0)

    # 2. Levine PhenoAge & biological age acceleration
    xb_nocrp = (
        -19.907
        - 0.0336 * alb * 10.0
        + 0.0095 * creat * 88.4
        + 0.1953 * gluc / 18.016
        - 0.0120 * lymph_pct
        + 0.0268 * mcv
        + 0.3306 * rdw
        + 0.00188 * alp
        + 0.0554 * wbc
        + 0.0804 * age
    )
    log_crp_dl = np.log(np.maximum(crp / 10.0, 0.01))
    crp_term = 0.0954 * np.where(np.isnan(log_crp_dl), -1.514, log_crp_dl)
    xb_full = xb_nocrp + crp_term
    out["pheno_xb_nocrp"] = xb_nocrp
    out["pheno_xb_full"] = xb_full
    out["pheno_bio_nocrp"] = xb_nocrp - 0.0804 * age
    out["pheno_bio_full"] = xb_full - 0.0804 * age

    # 3. Renal & electrolytes
    kappa = np.where(sex_male > 0.5, 0.9, 0.7)
    alpha = np.where(sex_male > 0.5, -0.302, -0.241)
    cr_k = creat / kappa
    egfr = (
        142.0
        * (np.minimum(cr_k, 1.0) ** alpha)
        * (np.maximum(cr_k, 1.0) ** -1.200)
        * (0.9938 ** age)
        * np.where(sex_male > 0.5, 1.0, 1.012)
    )
    out["egfr_ckdepi2021"] = egfr
    out["egfr_low"] = np.maximum(0.0, 60.0 - egfr)
    out["bun_creat_ratio"] = bun / creat
    out["log_bun_creat"] = np.log(bun / creat)
    out["osmolality"] = 2.0 * na + gluc / 18.0 + bun / 2.8
    out["anion_gap"] = na - (cl + hco3)
    out["corr_calcium"] = ca + 0.8 * (4.0 - alb)
    out["na_k_ratio"] = na / k
    out["na_dev"] = np.abs(na - 140.0)
    out["k_dev"] = np.abs(k - 4.2)
    out["hco3_dev"] = np.abs(hco3 - 24.0)
    out["ca_phos_prod"] = ca * phos
    out["uric_creat_ratio"] = uric / creat

    # 4. Liver, metabolic & nutrition
    out["ast_alt_ratio"] = ast / alt
    out["log_ast_alt"] = np.log(ast / alt)
    fib4 = (age * ast) / (plt_ * np.sqrt(alt))
    out["fib4"] = fib4
    out["log_fib4"] = np.log(np.maximum(fib4, 0.05))
    apri = (ast / 40.0) / plt_ * 100.0
    out["log_apri"] = np.log(np.maximum(apri, 0.01))
    out["alb_glob_ratio"] = alb / glob
    out["non_hdl"] = tchol - hdl
    out["chol_hdl_ratio"] = tchol / hdl
    out["tg_hdl_ratio"] = tg / hdl
    out["log_tg_hdl"] = np.log(tg / hdl)
    out["tyg_index"] = np.log(tg * gluc / 2.0)
    out["gluc_hba1c_ratio"] = gluc / hba1c
    out["glycemic_gap"] = gluc - (28.7 * hba1c - 46.7)
    out["ldh_alb_ratio"] = ldh / alb
    out["alp_alb_ratio"] = alp / alb
    out["ggt_alb_ratio"] = ggt / alb
    out["log_ggt_alb"] = np.log(ggt / alb)
    out["tchol_low"] = np.maximum(0.0, 180.0 - tchol)

    # 5. Hematology & systemic inflammation
    lymph_abs = wbc * lymph_pct / 100.0
    neut_abs = wbc * neut_pct / 100.0
    mono_abs = wbc * mono_pct / 100.0
    eos_abs = wbc * eos_pct / 100.0
    out["lymph_abs"] = lymph_abs
    out["neut_abs"] = neut_abs
    out["mono_abs"] = mono_abs
    out["eos_abs"] = eos_abs

    nlr = neut_pct / lymph_pct
    out["nlr"] = nlr
    out["log_nlr"] = np.log(nlr)
    out["plr"] = plt_ / np.maximum(lymph_abs, 0.05)
    out["log_plr"] = np.log(out["plr"])
    out["lmr"] = lymph_pct / mono_pct
    out["log_lmr"] = np.log(out["lmr"])
    sii = plt_ * neut_abs / np.maximum(lymph_abs, 0.05)
    out["log_sii"] = np.log(np.maximum(sii, 1.0))
    siri = neut_abs * mono_abs / np.maximum(lymph_abs, 0.05)
    out["log_siri"] = np.log(np.maximum(siri, 0.01))

    out["rar"] = rdw / alb
    out["hrr"] = hgb / rdw
    out["pni"] = 10.0 * alb + 5.0 * lymph_abs
    out["gnri_proxy"] = 14.89 * alb + 41.7 * np.minimum(bmi / 22.0, 1.0)
    out["mchc"] = hgb / hct * 100.0
    out["rdw_mcv_ratio"] = rdw / mcv
    out["anemia_gap"] = hgb - np.where(sex_male > 0.5, 13.0, 12.0)
    out["anemia_sev"] = np.maximum(0.0, -out["anemia_gap"])
    out["crp_alb_ratio"] = crp / alb
    out["log_crp_alb"] = np.log(crp / alb)
    out["iron_hgb_ratio"] = iron / hgb
    out["plt_low"] = np.maximum(0.0, 150.0 - plt_)

    # 6. Cardiovascular, vitals & anthropometrics
    pp = sbp - dbp
    map_ = dbp + pp / 3.0
    out["pulse_pressure"] = pp
    out["map"] = map_
    out["shock_index"] = pulse / sbp
    out["rpp"] = pulse * sbp / 1000.0
    out["pp_map_ratio"] = pp / np.maximum(map_, 30.0)
    out["sbp_low"] = np.maximum(0.0, 115.0 - sbp)
    out["dbp_low"] = np.maximum(0.0, 70.0 - dbp)

    whtr = waist / height
    out["whtr"] = whtr
    out["absi"] = (waist / 100.0) / ((bmi ** (2.0 / 3.0)) * np.sqrt(height / 100.0))
    ecc_inner = 1.0 - ((waist / (2.0 * np.pi)) / (0.5 * height)) ** 2
    out["bri"] = 364.2 - 365.5 * np.sqrt(np.clip(ecc_inner, 0.0, 1.0))
    out["bmi_low"] = np.maximum(0.0, 25.0 - bmi)
    out["bmi_high"] = np.maximum(0.0, bmi - 25.0)
    out["bmi_sq"] = (bmi - 26.0) ** 2
    out["weight_per_height"] = weight / height
    out["creat_per_weight"] = creat / weight
    out["creat_bmi_ratio"] = creat / bmi

    # 7. Log transforms of skewed labs
    for c in SKEWED_COLS:
        floor = 0.05 if c in ("crp_mg_l", "bilirubin_mg_dl") else (0.15 if c == "creatinine_mg_dl" else 1.0)
        out[f"log_{c}"] = np.log(_pos(df[c], floor))

    # 8. Clinical age & sex interactions
    out["age_x_sex"] = age * sex_male
    out["age_x_bmi"] = age * bmi
    out["age_x_bmi_low"] = age * out["bmi_low"]
    out["age_x_whtr"] = age * whtr
    out["age_x_absi"] = age * out["absi"]
    out["age_x_alb"] = age * alb
    out["age_x_rdw"] = age * rdw
    out["age_x_egfr"] = age * egfr
    out["age_x_pp"] = age * pp
    out["age_x_dbp"] = age * dbp
    out["age_x_tchol"] = age * tchol
    out["age_x_hgb"] = age * hgb
    out["age_x_pulse"] = age * pulse
    out["sex_x_hgb"] = sex_male * hgb
    out["sex_x_creat"] = sex_male * creat
    out["sex_x_uric"] = sex_male * uric
    out["sex_x_hdl"] = sex_male * hdl
    out["sex_x_waist"] = sex_male * waist
    out["sex_x_bmi"] = sex_male * bmi

    return pd.DataFrame(out, index=df.index)


def fit_breslow_cox(X_s: np.ndarray, t_s: np.ndarray, e_s: np.ndarray,
                    l2_alpha: float = 180.0, horizon_tau: float | None = 60.0, maxiter: int = 65) -> np.ndarray:
    """Exact O(N) penalized Breslow Cox PH via L-BFGS-B on pre-sorted arrays."""
    we_s = e_s if horizon_tau is None else e_s * np.exp(-t_s / horizon_tau)
    change = np.flatnonzero(np.diff(t_s) != 0) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(t_s)]))
    grp_id = np.repeat(np.arange(len(starts)), ends - starts)
    d_grp = np.add.reduceat(we_s, starts)
    total_w = float(np.sum(we_s))
    w0 = np.zeros(X_s.shape[1], dtype=np.float64)

    def fun_and_grad(w):
        f = X_s @ w
        f_max = float(np.max(f))
        exp_f = np.exp(np.clip(f - f_max, -500.0, 0.0))
        exp_grp = np.add.reduceat(exp_f, starts)
        S_grp = np.maximum(np.cumsum(exp_grp[::-1])[::-1], 1e-300)
        log_S = np.log(S_grp) + f_max
        nll = -(np.dot(we_s, f) - np.dot(d_grp, log_S)) / total_w
        loss = nll + 0.5 * (l2_alpha / total_w) * np.dot(w, w)
        A_grp = np.cumsum(d_grp / S_grp)
        g_f = (-we_s + exp_f * A_grp[grp_id]) / total_w
        grad = (X_s.T @ g_f) + (l2_alpha / total_w) * w
        return loss, grad

    res = minimize(
        fun_and_grad, w0, method="L-BFGS-B", jac=True,
        options={"maxiter": maxiter, "ftol": 1e-7, "gtol": 1e-4},
    )
    return res.x


def std_by_train(tr_pred: np.ndarray, te_pred: np.ndarray) -> np.ndarray:
    """Standardize test predictions using training prediction mean/std (zero test leakage)."""
    mu = float(np.mean(tr_pred))
    sd = float(np.std(tr_pred)) + 1e-12
    return (te_pred - mu) / sd


def main():
    t0 = time.perf_counter()
    train = pd.read_csv(HERE / "train.csv")
    test_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "test.csv"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "predictions.csv"
    test = pd.read_csv(test_path)

    Xtr_df = build_features(train)
    Xte_df = build_features(test)
    t_all = train["time_months"].to_numpy(dtype=np.float64)
    e_all = train["event"].to_numpy(dtype=np.float64)

    # --- Shared Spline + Standardized design matrix for CoxSpline models ---
    cols = list(Xtr_df.columns)
    medians = Xtr_df.median()
    q_lo = Xtr_df.quantile(0.001)
    q_hi = Xtr_df.quantile(0.999)

    Xtr_imp = Xtr_df[cols].fillna(medians).clip(lower=q_lo, upper=q_hi, axis=1)
    Xte_imp = Xte_df[cols].fillna(medians).clip(lower=q_lo, upper=q_hi, axis=1)

    sc_lin = StandardScaler()
    Xtr_lin = sc_lin.fit_transform(Xtr_imp.to_numpy(dtype=np.float64))
    Xte_lin = sc_lin.transform(Xte_imp.to_numpy(dtype=np.float64))

    sp = SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="linear", include_bias=False)
    sc_sp = StandardScaler()
    Xtr_sp = sc_sp.fit_transform(sp.fit_transform(Xtr_imp[SPLINE_COLS].to_numpy(dtype=np.float64)))
    Xte_sp = sc_sp.transform(sp.transform(Xte_imp[SPLINE_COLS].to_numpy(dtype=np.float64)))

    Xm_tr = np.hstack([Xtr_lin, Xtr_sp])
    Xm_te = np.hstack([Xte_lin, Xte_sp])

    # Pre-sort once for both Breslow Cox models
    order = np.argsort(t_all, kind="mergesort")
    Xm_s = np.ascontiguousarray(Xm_tr[order], dtype=np.float64)
    t_s = t_all[order]
    e_s = e_all[order]

    # Model 1: CoxSpline (short-horizon exponential weighting tau=60m)
    w_cs60 = fit_breslow_cox(Xm_s, t_s, e_s, l2_alpha=180.0, horizon_tau=60.0, maxiter=55)
    p_cs60 = std_by_train(Xm_tr @ w_cs60, Xm_te @ w_cs60)

    # Model 2: CoxSpline (full horizon)
    w_csf = fit_breslow_cox(Xm_s, t_s, e_s, l2_alpha=180.0, horizon_tau=None, maxiter=55)
    p_csf = std_by_train(Xm_tr @ w_csf, Xm_te @ w_csf)

    # --- LightGBM models (float32, fast max_bin=127, deterministic, 2 threads) ---
    Xtr_lgb = Xtr_df.to_numpy(dtype=np.float32)
    Xte_lgb = Xte_df.to_numpy(dtype=np.float32)

    base_lgb = {
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 24,
        "max_bin": 127,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.45,
        "reg_alpha": 2.0,
        "reg_lambda": 12.0,
        "n_jobs": 2,
        "deterministic": True,
        "force_col_wise": True,
        "verbose": -1,
    }

    # Model 3: Native C++ Poisson Survival LGB (H=60m, centered exposure offset)
    tu60 = np.maximum(np.minimum(t_all, 60.0), 0.5)
    eu60 = ((e_all == 1) & (t_all <= 60.0)).astype(np.float64)
    init60 = np.log(tu60) + np.log(float(eu60.sum()) / float(tu60.sum()))
    dtr_p60 = lgb.Dataset(Xtr_lgb, label=eu60, init_score=init60, free_raw_data=True)
    m_p60 = lgb.train(dict(base_lgb, objective="poisson", poisson_max_delta_step=1.0, seed=42),
                      dtr_p60, num_boost_round=180)
    p_p60 = std_by_train(m_p60.predict(Xtr_lgb, raw_score=True), m_p60.predict(Xte_lgb, raw_score=True))

    # Model 4: Native C++ Extra-Trees Poisson Survival LGB (full horizon, randomized splits)
    tuf = np.maximum(t_all, 0.5)
    initf = np.log(tuf) + np.log(float(e_all.sum()) / float(tuf.sum()))
    dtr_pf = lgb.Dataset(Xtr_lgb, label=e_all, init_score=initf, free_raw_data=True)
    m_pf = lgb.train(dict(base_lgb, objective="poisson", poisson_max_delta_step=1.0,
                          extra_trees=True, num_leaves=31, colsample_bytree=0.40, seed=101),
                     dtr_pf, num_boost_round=200)
    p_pf = std_by_train(m_pf.predict(Xtr_lgb, raw_score=True), m_pf.predict(Xte_lgb, raw_score=True))

    # Model 5: Native C++ Binary Mortality LGB (48-month short-term horizon)
    valid48 = ((e_all == 1) & (t_all <= 48.0)) | (t_all >= 48.0)
    y48 = ((e_all == 1) & (t_all <= 48.0)).astype(np.float64)
    dtr_b48 = lgb.Dataset(Xtr_lgb[valid48], label=y48[valid48], free_raw_data=True)
    m_b48 = lgb.train(dict(base_lgb, objective="binary", seed=202), dtr_b48, num_boost_round=160)
    p_b48 = std_by_train(m_b48.predict(Xtr_lgb, raw_score=True), m_b48.predict(Xte_lgb, raw_score=True))

    # Weighted diverse ensemble
    risk = 0.35 * p_cs60 + 0.15 * p_csf + 0.25 * p_p60 + 0.15 * p_pf + 0.10 * p_b48
    risk = np.clip(np.nan_to_num(risk, nan=0.0, posinf=1e4, neginf=-1e4), -1e5, 1e5)

    out = pd.DataFrame({"row_id": test["row_id"], "risk": risk})
    out.to_csv(out_path, index=False, float_format="%.6f")
    print(f"wrote {out_path} ({len(out)} rows) in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
