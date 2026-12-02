"""Track 1 baseline: published Levine PhenoAge (Levine et al., Aging 2018).

Nine routine blood biomarkers + chronological age, fixed published coefficients (no fitting).
Higher PhenoAge = higher predicted all-cause mortality risk.

Run:  python baseline.py      -> writes predictions.csv (row_id,risk) for test.csv
      python baseline.py <features.csv> <out.csv>   (same model on another feature file)
Needs only numpy + pandas. Runs in a few seconds on a laptop CPU.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PHENO_INPUTS = ["age", "albumin_g_dl", "creatinine_mg_dl", "glucose_mg_dl", "crp_mg_l",
                "lymphocyte_pct", "mcv_fl", "rdw_pct", "alp_u_l", "wbc_k_ul"]


def phenoage(df: pd.DataFrame) -> np.ndarray:
    xb = (-19.907
          - 0.0336 * df["albumin_g_dl"] * 10.0            # g/L
          + 0.0095 * df["creatinine_mg_dl"] * 88.4        # umol/L
          + 0.1953 * df["glucose_mg_dl"] / 18.016         # mmol/L
          + 0.0954 * np.log(np.clip(df["crp_mg_l"] / 10.0, 0.01, None))  # ln(mg/dL)
          - 0.0120 * df["lymphocyte_pct"]
          + 0.0268 * df["mcv_fl"]
          + 0.3306 * df["rdw_pct"]
          + 0.00188 * df["alp_u_l"]
          + 0.0554 * df["wbc_k_ul"]
          + 0.0804 * df["age"])
    gamma = 0.0076927
    mort = 1.0 - np.exp(-np.exp(xb) * (np.exp(120 * gamma) - 1.0) / gamma)
    mort = np.clip(mort, 1e-12, 1 - 1e-12)
    return (141.50225 + np.log(-0.00553 * np.log(1.0 - mort)) / 0.090165).to_numpy()


def c_index(time_, event, risk, chunk=2000):
    """Harrell's C: fraction of comparable pairs where the earlier death has the higher risk."""
    time_, risk = np.asarray(time_, float), np.asarray(risk, float)
    idx = np.flatnonzero(np.asarray(event) == 1)
    conc = comp = 0.0
    for s in range(0, len(idx), chunk):
        i = idx[s:s + chunk]
        ok = time_[i, None] < time_[None, :]
        d = risk[i, None] - risk[None, :]
        conc += ((d > 0) & ok).sum() + 0.5 * ((d == 0) & ok).sum()
        comp += ok.sum()
    return conc / comp


def main():
    t0 = time.perf_counter()
    train = pd.read_csv(HERE / "train.csv")
    test_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "test.csv"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "predictions.csv"
    test = pd.read_csv(test_path)
    medians = train[PHENO_INPUTS].median()            # "training": impute missing labs
    val = train.sample(n=min(8000, len(train)), random_state=0)
    c_val = c_index(val["time_months"], val["event"], phenoage(val[PHENO_INPUTS].fillna(medians)))
    c_age = c_index(val["time_months"], val["event"], val["age"])
    risk = phenoage(test[PHENO_INPUTS].fillna(medians))
    pd.DataFrame({"row_id": test["row_id"], "risk": risk}).to_csv(out_path, index=False)
    print(f"local C-index on 8k train rows: PhenoAge={c_val:.4f}  (age alone={c_age:.4f})")
    print(f"wrote {out_path.name} ({len(test)} rows) in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
