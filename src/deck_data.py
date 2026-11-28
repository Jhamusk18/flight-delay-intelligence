"""Collect every number shown in the presentation into deck/deck_data.json.

The deck builder (deck/build_deck.js) reads only this file, so no slide number is typed by hand.
"""
from __future__ import annotations

import json

import pandas as pd

from common import REPORTS, ROOT, save_json


def j(p):
    return json.loads((REPORTS / p).read_text())


def main():
    eda, k = j("eda/eda_summary.json"), j("analytics/kpis.json")
    monthly = pd.read_csv(REPORTS / "eda/monthly.csv")
    carrier = pd.read_csv(REPORTS / "eda/by_carrier.csv").sort_values("rate", ascending=False)
    weather = pd.read_csv(REPORTS / "eda/by_origin_weather.csv", index_col=0).sort_values("rate", ascending=False)
    clf, reg, shp, oas, seg = (j("stage7/classification_summary.json"), j("stage8/regression_summary.json"),
                               j("stage9/shap_summary.json"), j("stage10/oas_summary.json"), j("stage6/segmentation_summary.json"))
    fs = pd.read_csv(REPORTS / "stage5/subset_comparison.csv")
    abl = pd.read_csv(REPORTS / "stage7/feature_group_ablation.csv")
    drift = pd.read_csv(REPORTS / "stage7/temporal_drift.csv")
    shap_imp = pd.read_csv(REPORTS / "stage9/shap_global_importance.csv")
    prof = pd.read_csv(REPORTS / "stage6/cluster_profiles.csv")
    oas_car = pd.read_csv(REPORTS / "stage10/oas_by_reporting_airline.csv")
    oas_ap = pd.read_csv(REPORTS / "stage10/oas_by_origin.csv")
    hour = pd.read_csv(REPORTS / "eda/by_hour.csv")
    phase1 = json.loads((REPORTS / "phase1/bts_audit.json").read_text())
    res = {r["model"]: r for r in clf["results"]}
    regs = {(r["task"], r["model"]): r for r in reg["results"]}
    save_json({
        "kpis": k, "eda": eda,
        "monthly": {"labels": monthly.ym.tolist(), "rate": monthly.rate.round(4).tolist(),
                    "mean_if_delayed": monthly.mean_if_delayed.round(1).tolist()},
        "hour": {"labels": hour.dep_hour.tolist(), "rate": hour.rate.round(4).tolist()},
        "carrier": {"labels": carrier.name.tolist(), "rate": carrier.rate.round(4).tolist(), "flights": carrier.flights.tolist()},
        "weather": {"labels": weather.index.tolist(), "rate": weather.rate.round(4).tolist(), "flights": weather.flights.astype(int).tolist()},
        "classification": {m: {kk: res[m].get(kk) for kk in ("test_pr_auc", "test_roc_auc", "test_precision", "test_recall",
                                                            "test_f1", "test_threshold", "val_pr_auc", "test_positive_rate",
                                                            "test_confusion", "fit_s", "train_rows", "train_pr_auc")} for m in res},
        "dbscan_used": clf["dbscan_enhanced_used"], "xgb_params": clf["xgb_params"],
        "regression": {f"{t}|{m}": v for (t, m), v in regs.items()}, "best_conditional_model": reg["best_conditional_model"],
        "conditional_by_band": reg["conditional_error_by_band"],
        "shap_top10": shap_imp.head(10)[["feature", "group", "mean_abs_shap", "share_of_total", "direction_spearman"]].round(4).to_dict("records"),
        "shap_group_share": shp["group_share"], "shap_local": shp["local_examples"],
        "oas": {kk: oas[kk] for kk in ("overall_oas_minutes_weighted", "flight_oas_mean", "share_flights_oas_ge_0_5",
                                        "share_flights_oas_eq_0", "ranking_sensitivity", "airport_oas_range", "oas_by_risk_decile")},
        "oas_carrier": oas_car[["name", "flights", "delay15_rate", "oas", "controllable_min_per_100_flights",
                                "external_min_per_100_flights"]].round(4).to_dict("records"),
        "oas_airports_top": oas_ap.head(10)[["Origin", "flights", "delay15_rate", "oas", "controllable_min_per_100_flights"]].round(4).to_dict("records"),
        "feature_selection": fs.to_dict("records"), "ablation": abl.to_dict("records"), "drift": drift.to_dict("records"),
        "segmentation": {"summary": seg, "profiles": prof.drop(columns=["top_carriers"]).round(4).to_dict("records")},
        "phase1": {"rows_total": phase1["rows_total"], "n_routes": phase1["n_routes"], "n_origin_airports": phase1["n_origin_airports"]},
    }, ROOT / "deck" / "deck_data.json")
    print("deck_data.json written")


if __name__ == "__main__":
    main()
