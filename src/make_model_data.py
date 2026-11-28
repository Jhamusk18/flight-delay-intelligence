"""Build the fixed modelling datasets used by every later stage.

* train : random 1,200,000 completed flights from 2022-02 .. 2023-06 (burn-in excluded),
          sampled proportionally per month (~13 % of the period). Training on all 9.3 M rows
          is impractical for RF / SFS / DBSCAN on 4 CPUs; XGBoost learning curves (Stage 7)
          check whether more data would help.
* val   : random 600,000 completed flights from 2023-07 .. 2023-09 (early stopping,
          thresholds, model choice).
* test  : ALL completed flights 2023-10 .. 2023-12 — never touched until final evaluation.
Same seed everywhere -> every stage sees identical rows.
"""
from __future__ import annotations

import glob

import pandas as pd

from common import ALL_FEATURES, FEAT_DIR, META, MODEL_DIR, SEED

N = {"train": 1_200_000, "val": 600_000, "test": None}


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cols = META + ["is_model_row", "burn_in"] + ALL_FEATURES
    parts = {k: [] for k in N}
    totals = {k: 0 for k in N}
    for f in sorted(glob.glob(str(FEAT_DIR / "part_*.parquet"))):
        d = pd.read_parquet(f, columns=cols)
        d = d[d.is_model_row & ~d.burn_in].drop(columns=["is_model_row", "burn_in"])
        for k in N:
            s = d[d.split.astype(str) == k]
            totals[k] += len(s)
            parts[k].append(s)
    for k, n in N.items():
        df = pd.concat(parts[k], ignore_index=True)
        if n:
            df = df.sample(n=n, random_state=SEED).sort_values("sched_dep_utc").reset_index(drop=True)
        df.to_parquet(MODEL_DIR / f"{k}.parquet", index=False)
        print(f"{k}: {len(df):,} rows of {totals[k]:,} available; delay15 rate {df.y_delay15.mean():.4f}")


if __name__ == "__main__":
    main()
