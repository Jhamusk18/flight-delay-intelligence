# Flight Delay Risk & Operational Intelligence — Final Report

U.S. domestic flights, January 2022 – December 2023. All figures are produced by the code in `src/` and stored
in `reports/`. Stage-level detail is in the other files in `docs/`.

## 1. Questions and answers

| Question | Answer from the data |
|---|---|
| Will a flight arrive ≥ 15 min late? (predicted 2 h before departure) | Partly predictable. XGBoost reaches **test PR-AUC 0.292** (random 0.150) and ROC-AUC 0.687 on 1.72 M unseen flights. At the validation-chosen threshold it catches 39 % of delays with 30 % precision. |
| If delayed, how many minutes? | **Not predictable** from pre-flight information: no model beats a constant (best R² 0.022, best MAE 39.1 min = constant). |
| Which factors drive delay, and which are actionable? | Route and airline recent delay history, time of day, congestion and weather drive the risk model. By BTS cause codes, **57.5 % of delay minutes are potentially airline-controllable** (OAS), and those are the delays the model sees least. |

## 2. Data (Phase 1, Stages 1–3)

* **BTS On-Time Performance:** 13,577,024 flights, 17 carriers, 372 origin airports, 7,163 routes. No
  duplicates; missingness is structural; delay causes are present exactly for delayed flights and sum to the delay.
* **NOAA LCD hourly weather:** 744 station-years for 372 airports. Mapping is validated against BTS route
  distances (median error 1.4 mi). LCD times are Local *Standard* Time and were converted to UTC.
* **Merge:** weather as-of 2 h before scheduled departure at origin and destination; 99.90 % / 99.89 % matched.
* **Cleaning:** 10 impossible rows and 3,191 flights without a time zone removed. Extreme delays were kept,
  and Isolation Forest was deliberately not used. **13,573,823 flights remain; 20.82 % of completed flights
  were delayed.**

## 3. Features and leakage control (Stage 4)

93 candidate features (calendar, airline/airport/route history, congestion, aircraft rotation, weather).
History features use only outcomes known before the prediction day, on a dense calendar grid with shrinkage.
Perturbation tests (with a positive control) prove that no future outcome reaches a feature.

**Leakage audit (Stage 7).** The three aircraft-rotation features turned out to encode post-flight information.
BTS records the tail number that actually flew, so aircraft swaps made during disruptions show up as impossible
negative turn buffers (0.6–0.8 % of flights, 83–89 % of them delayed). They were removed from all headline models,
leaving **90 features**. A test enforces this, and their effect is reported only as an upper bound
(test PR-AUC 0.373).

## 4. Feature selection (Stage 5)

ANOVA, mutual information, XGBoost gain, SHAP and forward SFS (temporal holdout) disagree: rank correlations
range from 0.29 to 0.65. On validation, all 93 features (PR-AUC 0.511) beat every reduced subset. SFS kept 13
features at 0.484 and 38 % of the training time; ANOVA's top 13 scored 0.387 and MI's top 13 scored 0.311.
**Selection did not improve accuracy.** It is useful only as a cost/latency trade-off.

## 5. DBSCAN operating regimes (Stage 6)

12-configuration grid (min_samples × k-distance eps). The chosen run (min_samples 100, eps 1.59) found
5 clusters plus 4.5 % noise, but the structure is weak (silhouette 0.18). Regimes follow weather severity:

| Regime | Share | Delay rate |
|---|---:|---:|
| Normal operations | 83.1 % | 19.8 % |
| Mild weather (origin / destination) | 4.1 % / 4.0 % | 24.6 % / 23.8 % |
| Severe weather (origin / destination) | 2.1 % / 2.2 % | 31.7 % / 26.3 % |
| **Noise = compound disruption** | 4.4 % | **43.0 %** |

Regime labels (val PR-AUC 0.4496) and regime-specific models (0.4460) did **not** beat the baseline (0.4531).
Segmentation is kept as a descriptive layer only.

## 6. Classification (Stage 7) — test quarter Oct–Dec 2023, 1,724,919 flights

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Random (positive rate) | 0.149 | 0.499 | 0.150 | 1.000 | 0.261 |
| Route delay-rate heuristic | 0.195 | 0.585 | 0.214 | 0.228 | 0.221 |
| Logistic Regression | 0.277 | 0.671 | 0.279 | 0.404 | 0.330 |
| Logistic Regression (class-balanced) | 0.276 | 0.671 | 0.280 | 0.396 | 0.328 |
| Random Forest (300k rows) | 0.281 | 0.678 | 0.311 | 0.308 | 0.310 |
| **XGBoost** (depth 10, lr 0.05, early-stopped) | **0.292** | **0.687** | 0.296 | 0.391 | **0.337** |
| *XGBoost + tail features (upper bound, not leakage-safe)* | *0.373* | *0.720* | | | |

Thresholds were chosen on validation (max F1) and frozen. Class weighting gave no gain, so SMOTE was not used.

**Feature-group ablation (test PR-AUC):** calendar + flight 0.194 → + history 0.236 → + congestion 0.242 →
+ weather 0.292 (final) → + tail rotation 0.373 (upper bound).

**Overfitting and data size:** train PR-AUC is 0.564 against 0.459 on validation. That is a moderate gap, held
in check by early stopping on validation. Validation PR-AUC is still rising slowly with data (0.442 at 75k rows
→ 0.459 at 1.2 M).

**Temporal drift:** the test quarter was unusually punctual (15.0 % delayed vs 23.1 % in validation). Ranking
quality held (ROC-AUC 0.68–0.69 per month vs 0.73), but the model over-predicted by 2–3 points and recall at the
frozen threshold fell to 33–43 %. In production the model needs monthly recalibration and threshold review.

## 7. Regression (Stage 8)

| Target (test) | Best model | MAE | RMSE | R² | Constant baseline MAE |
|---|---|---:|---:|---:|---:|
| Delay length, flights actually delayed (n = 258,383) | Linear Regression (R²) / XGBoost-log (MAE) | 47.8 / 39.1 | 94.7 / 97.0 | 0.022 / −0.026 | 39.1 |
| Arrival delay, all completed flights (n = 1,724,919) | Random Forest | 20.7 | 45.7 | 0.028 | 18.8 |

The conditional set is selected by the *true* outcome, not the classifier, so it is not filtered toward easy cases.
Errors explode in the tail (mean absolute error 870 min for 600+ min delays).

## 8. Explainability (Stage 9)

Top-5 SHAP drivers: 30-day route delay rate, departure time (cyclical), carrier 7-day delay rate, scheduled
arrival hour, carrier's scheduled flights that day. By group: temporal 28 %, weather 27 % (spread across
48 features), airport 15 %, airline 14 %, route 13 %. Example: the highest-risk test flight (UA DEN→SBP,
28 Oct 2023, 90 % risk) was driven by origin snow (severity 6, visibility 0.25 mi). It arrived 134 min late.
SHAP describes model behaviour, not causation.

## 9. Operational Actionability Score (Stage 10)

`OAS = Σ w_c · minutes_c / Σ minutes_c` with weights carrier 1.0, late aircraft 0.5, NAS / weather /
security 0. It is a project-specific, descriptive metric built from post-flight data only.

* 57.5 % of delay minutes are potentially controllable; 18.4 % of delayed flights are entirely external
  (OAS = 0).
* Airline ranking by controllable minutes per 100 flights is robust to the weights (Spearman 0.96–0.97). The
  top carriers are JetBlue, Frontier, Mesa, Allegiant and American. Airport OAS *share* rankings are less robust
  (0.64 under the broad weights), so airports are ranked by controllable minutes instead (0.96).
* Linked to the model: OAS is 0.78 among delayed flights the model rated lowest-risk and 0.52 among the
  highest-risk ones. Controllable delays are the least predictable.

## 10. Analytics, dashboard and recommendations (Stage 11)

`streamlit run app/streamlit_app.py` opens 9 tabs (overview, airlines, airports & routes, weather, regimes,
model performance, explainability, OAS, recommendations) and runs from the committed `reports/` tables alone.
Recommendations are in `docs/recommendations.md`.

## 11. Limitations

1. Temporal drift between validation and test (Section 6).
2. Tail-assignment information is unusable without planned assignments; the headline excludes it.
3. Delay duration is not predictable with pre-flight data.
4. BTS causes are carrier-reported; OAS weights are assumptions (stress-tested).
5. Models were trained on a 1.2 M-flight random sample for compute reasons (4 CPUs, 15 GB). Evaluation used
   the full test quarter.
6. Weather is from the airport's ASOS station 2 h ahead, not a forecast. En-route weather and ATC programmes
   are not observed.

## 12. Compute

Indicative times on 4 CPUs: Phase 1 downloads ~30 min; preprocessing + features ~10 min; feature selection
~10 min (SFS 6 min); XGBoost fit 1–2 min on 1.2 M × 90; Random Forest 2–3 min on 300k; full Stages 6–11 ≈ 1 h.

## 13. Reference: the first version of this project

The earlier slide deck reported 95 % accuracy, 99.8 % recall and ROC-AUC 0.66 on 179,338 aggregated
carrier–airport–month rows with a ~95 % "delay rate". Those rows almost always contain at least one delay, so
accuracy mostly reflected the majority class (its own confusion matrix recognised 8 of 974 on-time cases).
This rebuild moves to flight-level data, honest metrics and leakage control. The revised deck is
`deck/Flight_Delay_Prediction_Revised.pdf`.
