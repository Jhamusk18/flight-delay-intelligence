"""Stage 8 — Regression: how many minutes of arrival delay?

Two explicitly-scoped targets (both reported, neither cherry-picked):
  R1 "conditional"  — answers "IF delayed, how many minutes?"
        train on training flights with ArrDelay >= 15; evaluate on EVERY test flight that was
        actually delayed >= 15 min (selected by the true outcome, not by the classifier, so the
        evaluation set is not filtered toward easy cases).
  R2 "all flights"  — ArrDelay for every completed flight (early arrivals are negative).
Models: constant baseline (train median for MAE / mean for RMSE reference), Linear Regression,
Random Forest (300k subsample), XGBoost on raw minutes, XGBoost on log1p(minutes) (R1 only;
heavy right tail, skew ~10). Metrics on the original minute scale: MAE, RMSE, R^2.
Outliers: no rows are removed; extreme delays stay in train and test.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import viz
from common import ARTIFACTS, FIG, REPORTS, SEED, load_split, reg_metrics, save_json

OUT = REPORTS / "stage8"
XGB = dict(n_estimators=3000, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=50,
           tree_method="hist", n_jobs=4, random_state=SEED, early_stopping_rounds=50)


def run(task, tr, va, te, sel, y_col="y_arr_delay"):
    ytr, yva, yte = (d[y_col].to_numpy("float64") for d in (tr, va, te))
    rows, preds = [], {}

    def add(name, p_te, fit_s=None, n=None):
        preds[name] = p_te
        rows.append({"task": task, "model": name, **reg_metrics(yte, p_te), "fit_s": fit_s, "train_rows": n})
        print(rows[-1])

    add("baseline_train_median", np.full(len(te), np.median(ytr)))
    add("baseline_train_mean", np.full(len(te), ytr.mean()))
    t = time.perf_counter()
    lin = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LinearRegression()).fit(tr[sel], ytr)
    add("linear_regression", lin.predict(te[sel]), round(time.perf_counter() - t, 1), len(tr))
    sub = tr.sample(min(300_000, len(tr)), random_state=SEED)
    t = time.perf_counter()
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=50, max_features=0.33, n_jobs=4, random_state=SEED)
    rf.fit(sub[sel].fillna(-999), sub[y_col])
    add("random_forest", rf.predict(te[sel].fillna(-999)), round(time.perf_counter() - t, 1), len(sub))
    del rf
    t = time.perf_counter()
    mx = xgb.XGBRegressor(**XGB, objective="reg:squarederror").fit(tr[sel], ytr, eval_set=[(va[sel], yva)], verbose=False)
    add("xgboost_raw", mx.predict(te[sel]), round(time.perf_counter() - t, 1), len(tr))
    mx.save_model(ARTIFACTS / f"xgb_reg_{task}.json")
    if task == "conditional_if_delayed":
        t = time.perf_counter()
        ml = xgb.XGBRegressor(**XGB, objective="reg:squarederror").fit(tr[sel], np.log1p(ytr), eval_set=[(va[sel], np.log1p(yva))], verbose=False)
        add("xgboost_log_target", np.expm1(ml.predict(te[sel])), round(time.perf_counter() - t, 1), len(tr))
        ml.save_model(ARTIFACTS / "xgb_reg_conditional_log.json")
    return rows, preds, yte


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    viz.setup()
    sel = json.loads((REPORTS / "stage5/selected_features.json").read_text())["features"]
    tr, va, te = load_split("train"), load_split("val"), load_split("test")
    d = lambda df: df[df.y_arr_delay >= 15]
    r1, p1, y1 = run("conditional_if_delayed", d(tr), d(va), d(te), sel)
    r2, p2, y2 = run("all_completed_flights", tr, va, te, sel)
    res = pd.DataFrame(r1 + r2)
    res.to_csv(OUT / "regression_comparison.csv", index=False)

    # error by true-delay band for the best conditional model (where does it fail?)
    best1 = min((r for r in r1 if not r["model"].startswith("baseline")), key=lambda r: r["mae"])["model"]
    bands = pd.cut(y1, [15, 30, 60, 120, 240, 600, np.inf], right=False,
                   labels=["15-29", "30-59", "60-119", "120-239", "240-599", "600+"])
    band = pd.DataFrame({"band": bands, "abs_err": np.abs(p1[best1] - y1), "y": y1, "p": p1[best1]}).groupby("band", observed=True).agg(
        flights=("y", "size"), mean_actual=("y", "mean"), mean_predicted=("p", "mean"), mae=("abs_err", "mean"))
    band.to_csv(OUT / "conditional_error_by_band.csv")
    print(band.round(1).to_string())
    save_json({"results": res.to_dict("records"), "best_conditional_model": best1,
               "conditional_test_flights": int(len(y1)), "all_flights_test": int(len(y2)),
               "conditional_error_by_band": band.round(2).reset_index().to_dict("records")}, OUT / "regression_summary.json")

    fig, ax = viz.plt.subplots(figsize=(7.5, 3.4))
    b = band.reset_index()
    x = np.arange(len(b))
    ax.bar(x - 0.2, b.mean_actual, width=0.38, color=viz.SERIES[0], label="actual (mean)")
    ax.bar(x + 0.2, b.mean_predicted, width=0.38, color=viz.SERIES[1], label="predicted (mean)")
    ax.set_xticks(x, b.band)
    ax.set_xlabel("true delay band (minutes)"); ax.set_ylabel("minutes")
    ax.legend(loc="upper left")
    ax.set_title("Delay-length model: good for typical delays, under-predicts the extreme tail")
    viz.subtitle(ax, f"{best1}, test flights actually delayed ≥ 15 min (n={len(y1):,})")
    viz.save(fig, FIG / "reg_conditional_by_band.png")


if __name__ == "__main__":
    main()
