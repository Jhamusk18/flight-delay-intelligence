# Stages 5–6 — Feature Selection & DBSCAN Operational Segmentation

Code: `src/feature_selection.py`, `src/segmentation.py`. Outputs: `reports/stage5/`, `reports/stage6/`.

## Stage 5 — Feature selection (training data only)

Rankings were computed on an inner chronological split of the training sample
(inner-train 2022-02…2022-12 = 777,334 flights; inner-holdout 2023-01…2023-06 = 422,666).
The validation quarter was used only to compare the finished subsets.

| Method | What it measures | Cost |
|---|---|---:|
| ANOVA F-test | linear, one-feature-at-a-time class separation | 1.2 s |
| Mutual information (100k rows) | nonlinear one-feature dependence | 12.6 s |
| XGBoost gain | multivariate, model-based | 20.6 s |
| SHAP mean \|value\| (20k rows) | multivariate, consistent attribution | 7.5 s |
| Forward SFS (sklearn, PR-AUC, temporal PredefinedSplit, pool = 58 features) | greedy multivariate search | 377 s |

**The methods disagree.** Spearman rank agreement: ANOVA vs SHAP 0.29, ANOVA vs XGB gain 0.39,
MI vs SHAP 0.61. ANOVA and MI favour carrier/route history and departure hour; the model-based methods
also rank weather (snow, thunder, severity) and the aircraft turn buffer highly — features whose effect is
large but rare, which univariate tests under-weight.

**Subset comparison** (XGBoost, fixed hyper-parameters, trained on 1.2 M flights, validation 2023-07…09):

| Subset | Features | Val PR-AUC | Val ROC-AUC | Fit (s) |
|---|---:|---:|---:|---:|
| **All features** | 93 | **0.5107** | **0.7481** | 38.3 |
| SHAP top-30 | 30 | 0.4974 | 0.7415 | 20.9 |
| XGB-gain top-30 | 30 | 0.4932 | 0.7348 | 16.6 |
| Forward SFS | 13 | 0.4839 | 0.7295 | 14.4 |
| XGB-gain top-13 | 13 | 0.4795 | 0.7255 | 13.7 |
| ANOVA top-30 | 30 | 0.4690 | 0.7179 | 19.8 |
| SHAP top-13 | 13 | 0.4684 | 0.7220 | 13.6 |
| MI top-30 | 30 | 0.4651 | 0.7227 | 20.7 |
| ANOVA top-13 | 13 | 0.3874 | 0.6815 | 9.2 |
| MI top-13 | 13 | 0.3112 | 0.6084 | 13.4 |

Positive rate on validation = 0.230 (a random model's PR-AUC).

**Decision (rule fixed in advance: smallest subset within 0.002 PR-AUC of the best): keep all 93 features.**
*Post-hoc correction:* the Stage 7 leakage audit later removed the 3 tail-rotation features, so all headline
models use the remaining **90** features. The Stage 5 comparison above was run with them included; the
segmentation comparison below was re-run without them.
Feature selection did **not** improve performance here. It does buy efficiency: the 13-feature SFS subset keeps
95 % of the PR-AUC at 38 % of the training time, which would matter for a latency- or cost-constrained deployment.
Univariate filters (ANOVA, MI) were clearly the weakest selectors for this problem.

SFS selected: arr_hour, dep_hour, carrier_delay_rate_7d, carrier_sched_flights_day, route_delay_rate_30d,
route_delay_rate_exp, origin_sched_deps_hour, turn_buffer_min, tail_leg_of_day, o_wx_severity, d_wx_severity,
o_rel_humidity, d_dewpoint_f — every feature group is represented.

## Stage 6 — DBSCAN operational segmentation

Clustering space (pre-flight only): origin/destination/carrier 7-day delay rates, route 30-day delay rate,
log scheduled departures in the hour, origin and destination weather severity; standardised on training data.
Grid: min_samples ∈ {25, 50, 100} × eps at the 85/90/95/98th percentile of the k-distance curve (12 runs on
40,000 training flights). Rule: ≥ 2 clusters, noise ≤ 15 %, largest cluster ≤ 95 %, then best silhouette.

**Chosen: min_samples = 100, eps = 1.59 → 5 clusters + noise (4.5 %); silhouette 0.179, Davies–Bouldin 1.95.**
Every qualifying configuration had silhouette 0.16–0.18: the structure is **weak**, and the dominant cluster always
holds 85–89 % of flights. Larger eps collapses everything into one cluster.

Regimes (all 1.2 M training flights assigned through core samples):

| Regime | Share | Delay-15 rate | Mean delay | Profile |
|---|---:|---:|---:|---|
| Cluster 1 — normal operations | 83.1 % | 19.8 % | 5.6 min | no adverse weather at either end |
| Cluster 0 — mild destination weather | 4.0 % | 23.8 % | 9.8 min | destination severity 1 |
| Cluster 3 — mild origin weather | 4.1 % | 24.6 % | 10.4 min | origin severity 1 |
| Cluster 4 — severe destination weather | 2.2 % | 26.3 % | 13.4 min | destination severity 2 |
| Cluster 2 — severe origin weather | 2.1 % | 31.7 % | 18.4 min | origin severity 2 |
| **Noise — compound disruption** | 4.4 % | **43.0 %** | **32.1 min** | high recent delay pressure (origin 7-day rate 0.27 vs 0.21) and severe weather at the origin in 38.5 % / destination in 38.1 % of flights |

Weather-cause minutes rise from 4.0 % (normal) to 10.3–11.8 % (severe-origin, noise).
Honest reading: DBSCAN mostly separates flights along weather-severity levels (partly an artefact of the
integer severity index); its most useful output is the **noise set**, which isolates compound-disruption days
with more than twice the normal delay rate.

**Does segmentation help prediction?** (validation, final 90 leakage-safe features)

| Model | Val PR-AUC | Val ROC-AUC |
|---|---:|---:|
| A. Baseline XGBoost | **0.4531** | **0.7233** |
| B. + regime one-hot | 0.4496 | 0.7228 |
| C. Regime-specific XGBoost (5 models) | 0.4460 | 0.7196 |

(The same ranking held with the 93-feature set before the leakage audit: 0.5107 / 0.5096 / 0.5026.)

No. The gradient-boosted trees already split on the same weather and history features, so regime labels add no
information, and splitting the data for regime-specific models loses statistical strength. **The DBSCAN-enhanced
model is therefore not adopted**; segmentation is kept as a descriptive / monitoring layer (dashboard tab
"Operating regimes").
