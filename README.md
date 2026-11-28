# Flight Delay Risk & Operational Intelligence

A leakage-safe, explainable tabular-ML project on **13.6 million U.S. domestic flights (BTS On-Time Performance,
2022–2023)** joined with **NOAA hourly airport weather**. It answers three questions:

1. **Will a flight arrive ≥ 15 min late?** Predicted 2 hours before departure.
2. **If delayed, how many minutes?**
3. **What drives delays, and how much of the delay is within an airline's control?**

Every number in this README, the reports, the dashboard and the slide deck is produced by the code here.

## Headline results (held-out test quarter, Oct–Dec 2023, 1.72 M flights)

| | Result |
|---|---|
| Delay-risk classifier (XGBoost, 90 features) | **PR-AUC 0.292** vs 0.150 random; ROC-AUC 0.687; recall 39 %, precision 30 % |
| Baselines | route-history heuristic 0.195 · Logistic Regression 0.277 · Random Forest 0.281 |
| Delay length (if delayed) | **Not predictable** 2 h ahead: best R² 0.022; no model beats a constant on MAE |
| Operational Actionability Score | **57.5 %** of delay minutes potentially airline-controllable |
| Key insight | Controllable delays are the least predictable: OAS 0.78 in the lowest-risk tenth vs 0.52 in the highest |
| DBSCAN | 5 weather-driven regimes + a compound-disruption "noise" group (4.4 % of flights, 43 % delayed); no predictive gain |
| Leakage audit | Recorded tail numbers leak post-flight aircraft swaps. Removed; with them PR-AUC would be 0.373 (upper bound only) |

Full write-up: **[`docs/final_report.md`](docs/final_report.md)** · Recommendations: [`docs/recommendations.md`](docs/recommendations.md) ·
Slides: [`deck/Flight_Delay_Prediction_Revised.pdf`](deck/Flight_Delay_Prediction_Revised.pdf) · CV summary: [`docs/cv_summary.md`](docs/cv_summary.md)

## Dashboard

```bash
pip install -r requirements.txt
```

```bash
streamlit run app/streamlit_app.py
```

The dashboard has 9 tabs: overview, airlines, airports & routes, weather, operating regimes, model performance,
explainability, actionability (OAS) and recommendations. It reads only the small tables committed in `reports/`,
so it works without downloading the data.

## Reproduce everything

```bash
./run_pipeline.sh
```

This downloads ~1.3 GB from BTS and NOAA and takes roughly 2–3 hours on 4 CPUs. The stages, in order:

| Stage | Script | Output |
|---|---|---|
| 1 Acquisition & integration | `download_bts.py`, `download_noaa.py`, `validate_station_map.py`, `build_weather_table.py`, `merge_flights_weather.py` | 13.58 M flights + origin/destination weather (99.9 % matched) |
| 2 EDA | `eda.py` | `reports/eda/`, `reports/figures/eda_*` |
| 3 Preprocessing | `preprocess.py` | 7 logged cleaning steps |
| 4 Feature engineering | `features.py`, `tests/test_leakage.py`, `feature_report.py` | 93 candidate features, leakage tests |
| 5 Feature selection | `feature_selection.py` | ANOVA, MI, XGB gain, SHAP, forward SFS; subset comparison |
| 6 DBSCAN segmentation | `segmentation.py` | tuned grid, regime profiles, supervised comparison |
| 7 Classification | `classification.py` | benchmarks, ablation, learning curve, drift |
| 8 Regression | `regression.py` | conditional and all-flight delay length |
| 9 SHAP | `explain.py` | global, group, dependence and local explanations |
| 10 OAS | `oas.py` | controllable vs external delay, sensitivity analysis |
| 11 Analytics & dashboard | `analytics.py`, `app/streamlit_app.py` | dashboard tables |
| 12 Report & deck | `deck_data.py`, `deck_text.py`, `deck/build_deck.js` | slides generated from results |

Design choices that matter:
- **Time-ordered splits.** Train Feb 2022–Jun 2023, validate Jul–Sep 2023, test Oct–Dec 2023. January 2022 is a burn-in period for the rolling features.
- **Leakage rule.** History features only use flights whose outcome was known before the prediction day. Weather is taken as of 2 h before departure.
- **Imbalance.** Handled with PR-AUC and a threshold chosen on validation, not with SMOTE. Long delays are kept, not filtered out with Isolation Forest.
- **Report negatives.** Feature selection and DBSCAN were benchmarked against simpler baselines, and both lost.

## Repository layout

```
src/        pipeline code (one script per stage) and shared helpers (common.py, viz.py)
tests/      leakage tests (perturbation + positive control, tail-feature exclusion)
app/        Streamlit dashboard
reports/    metrics, tables and figures produced by the pipeline (committed)
docs/       stage write-ups, final report, recommendations, feature dictionary, CV summary
deck/       slide deck builder + generated PPTX/PDF
config/     shared settings
data/       raw/interim/processed data (git-ignored; rebuilt by the pipeline)
```

## Data sources

* U.S. DOT Bureau of Transportation Statistics, Reporting Carrier On-Time Performance (`transtats.bts.gov/PREZIP`)
* NOAA NCEI Local Climatological Data (hourly ASOS) and ISD station history (`ncei.noaa.gov`)
