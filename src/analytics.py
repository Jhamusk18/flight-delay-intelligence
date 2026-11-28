"""Stage 11 — Analytics layer: small, committed tables that power the dashboard.

Everything is aggregated from the processed data / model outputs so the Streamlit app runs
from reports/ alone (no 1 GB data download needed to view it).
Outputs in reports/analytics/.
"""
from __future__ import annotations

import glob
import json

import pandas as pd

from common import MODEL_DIR, REPORTS, ROOT, save_json

OUT = REPORTS / "analytics"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime", "status", "y_delay15", "y_arr_delay"]
    df = pd.concat((pd.read_parquet(f, columns=cols) for f in
                    sorted(glob.glob(str(ROOT / "data/processed/flights_clean/part_*.parquet")))), ignore_index=True)
    c = df[df.status == "completed"].copy()
    c["dep_hour"] = (c.CRSDepTime.astype(int) // 100) % 24
    c["dow"] = c.FlightDate.dt.dayofweek

    # hour x weekday heatmap
    c.groupby(["dow", "dep_hour"]).y_delay15.agg(["mean", "size"]).rename(columns={"mean": "delay15_rate", "size": "flights"}) \
        .to_csv(OUT / "heatmap_dow_hour.csv")

    # route table (volume >= 3000 flights) joined with OAS
    c["route"] = c.Origin.astype(str) + "-" + c.Dest.astype(str)
    r = c.groupby("route").agg(flights=("y_delay15", "size"), delay15_rate=("y_delay15", "mean"),
                               mean_arr_delay=("y_arr_delay", "mean"),
                               mean_delay_if_delayed=("y_arr_delay", lambda x: x[x >= 15].mean()))
    r = r[r.flights >= 3000]
    oas = pd.read_csv(REPORTS / "stage10/oas_by_route.csv", index_col=0)[["oas", "controllable_min_per_100_flights"]]
    r.join(oas).sort_values("flights", ascending=False).to_csv(OUT / "routes.csv")

    # status mix by month (cancellations matter for operations)
    df["month"] = df.FlightDate.dt.to_period("M").astype(str)
    df.groupby("month").status.value_counts(normalize=True).unstack().to_csv(OUT / "status_by_month.csv")

    # model: predicted vs actual on the test quarter by carrier and airport (calibration by segment)
    p = pd.read_parquet(MODEL_DIR / "test_predictions.parquet")
    for key in ("Reporting_Airline", "Origin"):
        g = p.groupby(key, observed=True).agg(flights=("y_delay15", "size"), actual_rate=("y_delay15", "mean"),
                                              predicted_rate=("p_delay", "mean"), flagged_share=("flagged", "mean"))
        g[g.flights >= (0 if key == "Reporting_Airline" else 3000)].to_csv(OUT / f"test_pred_vs_actual_{key.lower()}.csv")

    # one KPI file for the dashboard header
    eda = json.loads((REPORTS / "eda/eda_summary.json").read_text())
    clf = json.loads((REPORTS / "stage7/classification_summary.json").read_text())
    reg = json.loads((REPORTS / "stage8/regression_summary.json").read_text())
    oas_s = json.loads((REPORTS / "stage10/oas_summary.json").read_text())
    xgb_res = [r for r in clf["results"] if r["model"] == "xgboost"][0]
    best_cond = [r for r in reg["results"] if r["task"] == "conditional_if_delayed" and r["model"] == reg["best_conditional_model"]][0]
    save_json({"flights_total": eda["flights_total"], "flights_completed": eda["flights_completed"],
               "delay15_rate": eda["delay15_rate"], "cancel_rate": eda["cancel_rate"],
               "mean_delay_if_delayed": eda["mean_arr_delay_if_delayed"], "median_delay_if_delayed": eda["median_arr_delay_if_delayed"],
               "overall_oas": oas_s["overall_oas_minutes_weighted"],
               "test_pr_auc": xgb_res["test_pr_auc"], "test_roc_auc": xgb_res["test_roc_auc"],
               "test_recall": xgb_res["test_recall"], "test_precision": xgb_res["test_precision"],
               "test_positive_rate": xgb_res["test_positive_rate"],
               "reg_conditional_model": reg["best_conditional_model"], "reg_conditional_mae": best_cond["mae"],
               "reg_conditional_rmse": best_cond["rmse"], "reg_conditional_r2": best_cond["r2"]}, OUT / "kpis.json")
    print("analytics tables written:", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
