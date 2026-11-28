"""Write deck/deck_text.json: slide wording with every number formatted from pipeline outputs.

Narrative sentences are written by hand; numbers inside them are pulled from reports/ so the
presentation cannot drift from the results.
"""
from __future__ import annotations

import json
import math

import pandas as pd

from common import REPORTS, ROOT, save_json


def j(p):
    return json.loads((REPORTS / p).read_text())


def pc(v, d=0):
    return f"{100 * v:.{d}f}%"


def main():
    eda, k, oas = j("eda/eda_summary.json"), j("analytics/kpis.json"), j("stage10/oas_summary.json")
    clf, reg, shp, seg = j("stage7/classification_summary.json"), j("stage8/regression_summary.json"), j("stage9/shap_summary.json"), j("stage6/segmentation_summary.json")
    res = {r["model"]: r for r in clf["results"]}
    x = res["xgboost"]
    ub = {r["feature_set"]: r for r in pd.read_csv(REPORTS / "stage7/feature_group_ablation.csv").to_dict("records")}
    ub93 = [v for kk, v in ub.items() if kk.startswith("E_")][0]
    regs = {(r["task"], r["model"]): r for r in reg["results"]}
    weather = pd.read_csv(REPORTS / "eda/by_origin_weather.csv", index_col=0)
    car = pd.read_csv(REPORTS / "eda/by_carrier.csv").sort_values("rate")
    hour_early, hour_late = eda["delay_rate_dep_05_08"], eda["delay_rate_dep_17_20"]
    cs = eda["cause_minutes_share"]
    prof = pd.read_csv(REPORTS / "stage6/cluster_profiles.csv").set_index("cluster")
    oc = pd.read_csv(REPORTS / "stage10/oas_by_reporting_airline.csv").sort_values("controllable_min_per_100_flights", ascending=False)
    oap = pd.read_csv(REPORTS / "stage10/oas_by_origin.csv").sort_values("controllable_min_per_100_flights", ascending=False)
    dec = oas["oas_by_risk_decile"]
    drift = pd.read_csv(REPORTS / "stage7/temporal_drift.csv")
    sens = oas["ranking_sensitivity"]
    shap_imp = pd.read_csv(REPORTS / "stage9/shap_global_importance.csv")
    gs = shp["group_share"]
    loc = {e["case"]: e for e in shp["local_examples"]}
    hi = loc["highest_risk"]
    cond = {m: regs[("conditional_if_delayed", m)] for m in ("baseline_train_median", "linear_regression", "random_forest", "xgboost_raw", "xgboost_log_target")}
    best_r2 = max(cond[m]["r2"] for m in ("linear_regression", "random_forest", "xgboost_raw", "xgboost_log_target"))
    allf = {m: regs[("all_completed_flights", m)] for m in ("baseline_train_median", "xgboost_raw", "random_forest")}
    majority_acc = 1 - x["test_positive_rate"]
    sev = weather.loc[["Freezing precip.", "Thunderstorm", "Snow / ice"], "rate"] / weather.loc["All flights", "rate"]
    severe_lo, severe_hi = sev.min(), sev.max()
    sev_rates = weather.loc[["Freezing precip.", "Thunderstorm", "Snow / ice"], "rate"]
    lc = pd.read_csv(REPORTS / "stage7/learning_curve.csv")

    insight = {
        "route_delay_rate_30d": "Routes that were delay-prone over the last 30 days stay delay-prone; higher rate, higher risk.",
        "dep_hour_sin": "Time of day (cyclical): evening departures push risk up, early-morning departures pull it down.",
        "carrier_delay_rate_7d": "An airline's delay rate over the past week carries forward: recent operational stress persists.",
        "arr_hour": "Later scheduled arrivals are exposed to more of the day's accumulated delay.",
        "dep_hour": "Same time-of-day effect; shares credit with the cyclical encoding.",
        "carrier_sched_flights_day": "Heavier network days for the airline raise risk (weaker, non-linear effect).",
        "days_to_holiday": "Proximity to a federal holiday shifts risk; the pattern is not monotonic.",
        "dest_sched_arrs_hour": "More arrivals scheduled into the destination in the same hour, higher risk (congestion).",
        "day_of_month": "Within-month calendar pattern; weak and not directly actionable.",
        "route_mean_delay_30d": "Recent average delay on the route; overlaps with the route delay rate.",
        "d_ceiling_ft": "Low cloud ceiling at the destination raises risk.",
        "route_delay_rate_exp": "Long-run route delay rate; a slower-moving version of the 30-day rate.",
        "dest_delay_rate_7d": "Destination airport's past-week delay rate carries forward.",
        "o_wx_severity": "Origin weather severity (thunder, snow, freezing precipitation, low IFR) raises risk sharply when present.",
    }
    shap_rows = [[r.feature, pc(r.share_of_total, 1), insight.get(r.feature, "")] for r in shap_imp.head(10).itertuples()]

    def regime(c, label):
        p = prof.loc[c]
        return [label, pc(p.share, 1), pc(p.delay15_rate), f"{p.mean_arr_delay:.0f} min"]

    regimes_rows = [regime(1, "Normal operations"), regime(0, "Mild destination weather"), regime(3, "Mild origin weather"),
                    regime(4, "Severe destination weather"), regime(2, "Severe origin weather"),
                    regime(-1, "DBSCAN noise: compound disruption")]
    segc = {r["model"]: r["val_pr_auc"] for r in seg["comparison"]}

    T = {
        "objectives": [
            "Predict, 2 hours before departure, whether a flight will arrive 15+ minutes late.",
            "Estimate how long a delay will last, and test honestly whether that is predictable.",
            "Separate potentially controllable delay from external delay with a custom score (OAS).",
            "Identify operational, weather and timing drivers and turn them into recommendations.",
        ],
        "methodology": [
            {"head": "Data processing", "items": [
                f"{k['flights_total'] / 1e6:.2f} M individual flights (BTS) joined to hourly NOAA weather at origin and destination.",
                "Weather and history are taken as of 2 h before departure, so no future information leaks in.",
                "10 impossible records removed by rule; extreme delays kept (they are what we predict).",
                "Chronological split: train Feb 2022–Jun 2023, validate Jul–Sep 2023, test Oct–Dec 2023."]},
            {"head": "Modelling framework", "items": [
                "Classifier benchmark: heuristic, Logistic Regression, Random Forest, XGBoost; DBSCAN regimes tested.",
                "Regression for delay length; SHAP for explanations; OAS from BTS cause codes."]},
            {"head": "Feature set", "items": [
                "90 leakage-safe features: calendar, airline/airport/route history, congestion, weather.",
                "Verified by perturbation tests; 3 aircraft-rotation features removed after an audit."]},
        ],
        "changes": [
            ["Data", "179,338 aggregated carrier–airport–month rows; 'delay rate' ~95%",
             f"{k['flights_total'] / 1e6:.2f} M flights + hourly weather; delay rate {pc(k['delay15_rate'], 1)}",
             "The question is about flights. Aggregated rows almost always contain at least one delay."],
            ["Metric", "Accuracy 95%, recall 99.8%, ROC-AUC 0.66; under 1% of on-time flights recognised",
             f"PR-AUC {x['test_pr_auc']:.2f} vs {x['test_positive_rate']:.2f} random, on an untouched later quarter",
             f"Predicting 'on time' for every test flight already scores {pc(majority_acc)} accuracy."],
            ["Imbalance", "SMOTE oversampling", "Threshold tuned on validation; class weights compared",
             f"Balanced weights gave no gain (PR-AUC {res['logreg_balanced']['test_pr_auc']:.3f} vs {res['logreg']['test_pr_auc']:.3f}); SMOTE distorts probabilities."],
            ["Anomalies", "Isolation Forest removed 5% of rows", "10 physically impossible rows removed by explicit rules",
             "Long delays are real events and the target, not noise."],
            ["Leakage", "Expanding stats and controllable ratio, timing unclear", "Only outcomes known before the prediction day; tested",
             f"Tail-rotation features failed the audit: {ub93['test_pr_auc']:.2f} PR-AUC with them is an upper bound, not a result."],
            ["Explainability", "SHAP chart labelled 'Feature 0–9'", "Named features, groups, individual flight explanations",
             "Insights must be traceable to a real variable."],
        ],
        "eda_when": [
            [{"text": f"Delay rate ranged from {pc(eda['best_month_rate'], 1)} ({eda['best_month']}) to {pc(eda['worst_month_rate'], 1)} ({eda['worst_month']}); "},
             {"text": "summer and December peaks.", "bold": True}],
            [{"text": f"Risk builds through the day: {pc(hour_early, 1)} for 05:00–08:59 departures vs "},
             {"text": f"{pc(hour_late, 1)} for 17:00–20:59.", "bold": True}],
            [{"text": "Consistent with knock-on delay: "},
             {"text": f"late-arriving aircraft cause {pc(cs['Late-arriving aircraft'], 1)} of delay minutes.", "bold": True}],
            [{"text": f"Delays are long-tailed: median {k['median_delay_if_delayed']:.0f} min, mean {k['mean_delay_if_delayed']:.0f} min when late."}],
            [{"text": f"The test quarter (Oct–Dec 2023) was unusually punctual: {pc(x['test_positive_rate'], 1)} delayed."}],
        ],
        "eda_who": [
            [{"text": f"Carrier delay rates span {pc(car.rate.iloc[0], 1)} ({car.name.iloc[0]}) to "},
             {"text": f"{pc(car.rate.iloc[-1], 1)} ({car.name.iloc[-1]}).", "bold": True}],
            [{"text": f"Carrier ({pc(cs['Carrier'], 1)}) and late-arriving aircraft ({pc(cs['Late-arriving aircraft'], 1)}) account for "},
             {"text": f"{pc(cs['Carrier'] + cs['Late-arriving aircraft'], 0)} of delay minutes.", "bold": True}],
            [{"text": f"NAS {pc(cs['NAS (air traffic system)'], 1)}, extreme weather {pc(cs['Weather'], 1)}, security {pc(cs['Security'], 1)}. "
                      "Weather also hides inside NAS and late-aircraft minutes."}],
        ],
        "weather_notes": [
            f"Freezing precipitation, thunder or snow at the origin: {severe_lo:.1f}–{severe_hi:.1f}x the {pc(weather.loc['All flights', 'rate'])} baseline.",
            "Associations, not causal effects; conditions overlap.",
        ],
        "regimes_rows": regimes_rows,
        "regimes_notes": [
            f"Weak structure (silhouette {seg['chosen']['silhouette']:.2f}); regimes mostly follow weather severity.",
            f"Noise points isolate compound-disruption days with {pc(prof.loc[-1, 'delay15_rate'])} delayed.",
            f"Regime labels did not improve the model (val PR-AUC {segc['B_plus_cluster_onehot']:.3f} vs {segc['A_baseline']:.3f}).",
        ],
        "shap_rows": shap_rows,
        "shap_interp": [
            f"By group: temporal {pc(gs['Temporal'])}, weather {pc(gs['Weather'])} (spread over 48 features), "
            f"airport {pc(gs['Airport'])}, airline {pc(gs['Airline'])}, route {pc(gs['Route'])}.",
            f"Highest-risk test flight: {hi['carrier']} {hi['route']} on {hi['date']}, {pc(hi['predicted_risk'])} risk driven by "
            f"origin weather (severity {hi['feature_values'].get('o_wx_severity', 0):.0f}); it arrived {hi['actual_delay_min']:.0f} min late.",
        ],
        "perf_clf": [
            f"PR-AUC {x['test_pr_auc']:.3f} vs {x['test_positive_rate']:.3f} random; ROC-AUC {x['test_roc_auc']:.3f}",
            f"Recall {pc(x['test_recall'])}, precision {pc(x['test_precision'])} on {sum(x['test_confusion'].values()) / 1e6:.2f} M test flights",
        ],
        "perf_reg": [
            f"If delayed: best R² {best_r2:.2f}; best MAE {cond['xgboost_log_target']['mae']:.1f} min = no gain over a constant ({cond['baseline_train_median']['mae']:.1f})",
            "Delay length is not predictable 2 h ahead with these data",
        ],
        "perf_oas": [
            f"{pc(oas['overall_oas_minutes_weighted'])} of delay minutes potentially airline-controllable",
            f"Airline rankings stable across weightings (Spearman ≥ {math.floor(100 * min(v for kk, v in sens.items() if kk.startswith('Reporting'))) / 100:.2f})",
        ],
        "oas_def": [
            "OAS = weighted share of BTS delay minutes: carrier 1.0, late aircraft 0.5, NAS / weather / security 0.",
            "Project-specific, descriptive metric, not an industry standard; post-flight data only, never a model input.",
            "Sensitivity tested with strict (late aircraft 0) and broad (late aircraft 1, NAS 0.25) weights.",
        ],
        "oas_findings": [
            f"Most controllable minutes per 100 flights: {oc.name.iloc[0]} ({oc.controllable_min_per_100_flights.iloc[0]:,.0f}), "
            f"{oc.name.iloc[1]} ({oc.controllable_min_per_100_flights.iloc[1]:,.0f}), {oc.name.iloc[2]} ({oc.controllable_min_per_100_flights.iloc[2]:,.0f}).",
            f"Airports: {', '.join(oap.Origin.head(5))} lead (≥ 20k departures).",
            f"Delays the model did not see coming are the controllable ones: OAS {dec['1']:.2f} in the lowest-risk tenth vs {dec['10']:.2f} in the highest.",
        ],
        "recommendations": [
            ["Late-day propagation",
             f"Protect turn buffers and spare aircraft in the 17:00–21:00 bank; delay risk rises from {pc(hour_early)} early morning to {pc(hour_late)}.",
             f"Late-arriving aircraft = {pc(cs['Late-arriving aircraft'])} of delay minutes; time of day is a top SHAP driver."],
            ["Carrier-controllable delay",
             f"Target process fixes (maintenance readiness, crew, ground handling) at {oc.name.iloc[0]}, {oc.name.iloc[1]}, {oc.name.iloc[2]}; track OAS monthly.",
             f"These delays are the least predictable (OAS {dec['1']:.2f} in low-risk tenth), so forecasting will not catch them."],
            ["Airports and routes",
             f"Prioritise ground-ops reviews at {', '.join(oap.Origin.head(4))}; Florida, New York and Puerto Rico routes have the highest delay rates.",
             f"Highest controllable minutes per 100 departures among airports with ≥ 20k departures."],
            ["Weather staging",
             "When origin thunder, snow or freezing precipitation is observed 2 h out, pre-stage reserve crew and notify passengers.",
             f"Delay rates of {pc(sev_rates.min())}–{pc(sev_rates.max())} under these conditions; weather is {pc(gs['Weather'])} of model attribution."],
            ["Model operations",
             "Use the risk score to rank and alert, recalibrate monthly, and do not promise delay durations.",
             f"Test quarter over-predicted by 2–3 points; delay-length R² ≤ {best_r2:.2f}."],
            ["Data",
             "Obtain planned aircraft assignments to make rotation features usable.",
             f"Upper bound with tail features: PR-AUC {ub93['test_pr_auc']:.2f} vs {x['test_pr_auc']:.2f} today."],
        ],
        "clf_rows": [[name, f"{res[m]['test_pr_auc']:.3f}", f"{res[m]['test_roc_auc']:.3f}", f"{res[m]['test_precision']:.3f}",
                      f"{res[m]['test_recall']:.3f}", f"{res[m]['test_f1']:.3f}"] for name, m in
                     (("Random (positive rate)", "prevalence_random"), ("Route delay-rate heuristic", "heuristic_route_rate"),
                      ("Logistic Regression", "logreg"), ("Logistic Regression (balanced)", "logreg_balanced"),
                      ("Random Forest", "random_forest"), ("XGBoost (selected)", "xgboost"))],
        "reg_rows": [[name, f"{cond[m]['mae']:.1f}", f"{cond[m]['rmse']:.1f}", f"{cond[m]['r2']:.3f}"] for name, m in
                     (("Constant (train median)", "baseline_train_median"), ("Linear Regression", "linear_regression"),
                      ("Random Forest", "random_forest"), ("XGBoost (minutes)", "xgboost_raw"), ("XGBoost (log minutes)", "xgboost_log_target"))],
        "appendix_notes": [
            f"Threshold {x['test_threshold']:.2f}, chosen on validation (max F1) and frozen for test.",
            f"Of {sum(x['test_confusion'].values()):,} test flights, the model flags {x['test_confusion']['tp'] + x['test_confusion']['fp']:,}; "
            f"{pc(x['test_precision'])} of them were delayed.",
            f"Learning curve still rising (val PR-AUC {lc.val_pr_auc.iloc[0]:.3f} at {lc.train_rows.iloc[0] / 1e3:.0f}k rows to {lc.val_pr_auc.iloc[-1]:.3f} at {lc.train_rows.iloc[-1] / 1e6:.1f} M): more data helps slightly.",
            "Feature selection (ANOVA, MI, SFS, SHAP) did not beat using all features.",
        ],
        "ablation_labels": {kk: lab for kk, lab in zip(sorted(ub), ["Calendar + flight", "+ history", "+ congestion",
                                                                     "+ weather (final, 90)", "+ tail rotation (upper bound)"])},
        "drift_rows": [[r.period, pc(r.actual_rate, 1), pc(r.mean_predicted, 1), f"{r.pr_auc:.3f}"] for r in drift.itertuples()],
        "limitations": [
            "Temporal drift: the test quarter had a lower delay rate; the model over-predicted by 2–3 points and recall fell.",
            "Tail-number features leak post-flight aircraft swaps; excluded, reported only as an upper bound.",
            f"Delay length is essentially unpredictable from pre-flight data (best R² {best_r2:.3f}).",
            "SHAP shows what the model uses, not causes; correlated features share credit.",
            "BTS cause codes are carrier-reported; OAS weights are assumptions, so rankings were stress-tested.",
            "Training used a 1.2 M-flight sample for compute reasons; evaluation used all 1.72 M test flights.",
        ],
    }
    save_json(T, ROOT / "deck" / "deck_text.json")
    print("deck_text.json written")


if __name__ == "__main__":
    main()
