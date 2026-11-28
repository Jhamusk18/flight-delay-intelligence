"""Stage 4 — Feature sanity report (descriptive; not model selection).

* split sizes and positive rates
* missing % per feature
* univariate ROC-AUC of each feature vs y_delay15 on a TRAIN sample (burn-in excluded),
  oriented so AUC >= 0.5. A single feature with AUC > 0.9 would signal leakage.
Output: reports/phase4/feature_report.csv, reports/phase4/split_summary.csv
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import FEATURES  # noqa: E402

OUT = ROOT / "reports" / "phase4"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = [f.name for f in FEATURES]
    group = {f.name: f.group for f in FEATURES}
    df = pd.concat(pd.read_parquet(f, columns=["split", "burn_in", "is_model_row", "y_delay15"] + names)
                   for f in sorted(glob.glob(str(ROOT / "data/processed/features/part_*.parquet"))))
    m = df[df.is_model_row]
    split = m.assign(split=m.split.astype(str)).groupby("split").agg(
        flights=("y_delay15", "size"), delay15_rate=("y_delay15", "mean"))
    split.loc["burn_in (in train, excluded)"] = [int(m.burn_in.sum()), m.loc[m.burn_in, "y_delay15"].mean()]
    split.to_csv(OUT / "split_summary.csv")
    print(split)

    tr = m[(m.split == "train") & ~m.burn_in].sample(1_000_000, random_state=42)
    rows = []
    for c in names:
        x = tr[c].astype("float64")
        ok = x.notna()
        auc = roc_auc_score(tr.loc[ok, "y_delay15"], x[ok]) if x[ok].nunique() > 1 else np.nan
        rows.append({"feature": c, "group": group[c], "missing_pct": round(100 * df[c].isna().mean(), 3),
                     "train_auc": round(max(auc, 1 - auc), 4) if pd.notna(auc) else np.nan})
    r = pd.DataFrame(rows).sort_values("train_auc", ascending=False)
    r.to_csv(OUT / "feature_report.csv", index=False)
    print(r.head(20).to_string(index=False))
    print("...\nmax univariate AUC:", r.train_auc.max(), "| features with missing > 1%:",
          r.loc[r.missing_pct > 1, "feature"].tolist())


if __name__ == "__main__":
    main()
