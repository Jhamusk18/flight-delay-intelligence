# Stages 3–4 — Preprocessing & Leakage-Safe Feature Engineering

Code: `src/preprocess.py` → `src/features.py` → `tests/test_leakage.py` → `src/feature_report.py`.
All counts below come from `reports/phase3/preprocessing_log.csv` and `reports/phase4/`.

## Stage 3 — Preprocessing (step by step)

| Step | What | Why | Rows affected |
|---|---|---|---:|
| 1 | Keep 68 of 85 merged columns; float64 → float32 | Memory; months processed independently (all steps are row-wise) | 0 |
| 2 | Drop rule-detected anomalies: completed flight without arrival, `CRSElapsedTime ≤ 0`, elapsed ≠ air + taxi | Physically impossible records | 10 |
| 3 | Drop flights without origin timestamp | XWA has no weather station → no time zone → no leakage-safe timing | 3,191 |
| 4 | `status` ∈ {completed, cancelled, diverted}; targets `y_delay15`, `y_arr_delay` only for completed | Cancelled/diverted flights have no arrival delay; kept for analytics and history features | 301,482 non-model rows |
| 5 | `sched_arr_utc` = sched dep UTC + CRS elapsed; `outcome_known_utc` | Defines **when** each outcome becomes knowable (basis of the leakage rule) | 0 |
| 6 | Weather: no BKN/OVC layer → ceiling 30,000 ft + `ceiling_unlimited`; no gust → gust = sustained wind + `gusting`; unmatched obs left NaN + `wx_missing` | Separate *structural* missingness (a real state) from *true* missingness | e.g. 7.09 M origin rows with unlimited ceiling; 4,097 with no observation |
| 7 | Flag `ArrDelay ≥ 600` (`extreme_delay_flag`), do not delete | Real events; treatment (clip/log) benchmarked in Stage 8 on train quantiles | 18,851 |

**Result: 13,573,823 rows; 13,272,341 completed (model rows), 269,116 cancelled, 32,366 diverted; delay-15 rate 20.82 %.**

**Isolation Forest — not used.** The audit found 10 invalid rows, all caught by explicit rules. The remaining
extremes are genuine multi-hour delays, i.e. the signal we want to predict. An unsupervised anomaly detector
would remove true positives, so it is not justified on this data.

## Stage 4 — Feature engineering

**Prediction time** `t_pred` = scheduled departure − 2 h. **Leakage rule:** a historical feature for a flight
predicted on UTC day D may use only flights whose `outcome_known_utc` is on a day < D.
`outcome_known_utc` = actual arrival (completed), scheduled departure (cancelled), scheduled arrival + 6 h (diverted).

93 candidate features (full list with leakage basis: `docs/feature_dictionary.md`):

| Group | Count | Examples | Basis |
|---|---:|---|---|
| Temporal | 14 | month, quarter, day of week, dep/arr hour, sin/cos encodings, days to US federal holiday | deterministic from schedule |
| Flight | 3 | distance, scheduled block time, overnight | schedule |
| Airline | 7 | carrier delay rate & mean delay over 7 d / 30 d / expanding; carrier flights scheduled that day | lagged outcomes / timetable |
| Airport | 13 | origin & dest delay rate 7 d / 30 d, mean delay, cancel rate, historical taxi-out/in, scheduled movements per hour/day | lagged outcomes / timetable |
| Route | 5 | route delay rate & mean delay 30 d / expanding, route flights 30 d | lagged outcomes |
| Aircraft | 3 | scheduled turn buffer from previous leg, leg number of day, first leg | timetable + **recorded** tail number — **failed the Stage 7 leakage audit; excluded from headline models** |
| Weather | 48 | origin & dest temperature, visibility, wind, gust, precipitation, pressure, ceiling, present-weather flags, wind sin/cos, IFR/LIFR, heuristic severity index | as-of join at t_pred |

Implementation notes
* Rolling windows run on a dense group × calendar-day grid (so "7 days" is 7 calendar days even when a route
  has no flights), computed as `cumsum(D−1) − cumsum(D−1−w)`.
* Rates and means are shrunk toward the lagged global prior: `(k + 10·prior) / (n + 10)`.
* Schedule congestion counts include later-cancelled flights on purpose: the timetable is what is known ahead.
* January 2022 is flagged `burn_in` (30-day windows not yet full) and excluded from training.

### Leakage verification (`pytest tests/test_leakage.py` — 5 passed)
1. Rewriting every outcome known on/after D (flip labels, +500 min, +100 min taxi, 30 % → cancelled) leaves all
   history features for flights on D **bit-identical**.
2. Positive control: the same perturbation on day D−1 **changes** every 7-/30-day outcome statistic, so the test
   can detect leakage.
3. Schedule features are identical after perturbing all outcomes (they read no outcome columns).
4. No post-flight column is registered as a feature.
5. Weather observation age at t_pred is never negative.

### Sanity report (`reports/phase4/feature_report.csv`)
* Highest single-feature train ROC-AUC = **0.61** (scheduled departure hour), followed by route 30-day delay rate
  (0.61) and carrier 7-day delay rate (0.59). No single feature is suspiciously strong (> 0.9).
* Weather features are individually weak (best 0.56) because severe weather is rare. Their value has to be judged
  in multivariate models and in severe-weather subgroups, not by univariate AUC.
* Only three features have > 1 % missing: `turn_buffer_min` (3.2 %; first leg / no tail), `o_precip_in`, `d_precip_in`.

### Leakage audit finding (added after Stage 7)
The perturbation tests verify that no *outcome* reaches a feature. They cannot detect leakage through
*recorded assignments*. BTS stores the tail number that actually flew, so aircraft swaps made in response to
disruptions are baked into the rotation features: 0.6–0.8 % of flights have a physically impossible negative
scheduled turn buffer, and 83–89 % of those flights were delayed (vs ~21 % overall). Whether the assignment
was known 2 h before departure cannot be verified from BTS, so `turn_buffer_min`, `tail_leg_of_day` and
`first_leg_of_day` are excluded from every headline model (90 features remain) and reported only as a
labelled upper bound. `tests/test_leakage.py::test_headline_models_exclude_unverifiable_tail_features`
enforces this.

### Splits and temporal drift
| Split | Period | Completed flights | Delay-15 rate |
|---|---|---:|---:|
| train | 2022-02 → 2023-06 (Jan 2022 burn-in excluded) | 9,809,776 − 503,431 | 21.5 % |
| validation | 2023-07 → 2023-09 | 1,737,646 | 23.0 % |
| test | 2023-10 → 2023-12 | 1,724,919 | 15.0 % |

The test quarter has a markedly lower delay rate. Consequences: the PR-AUC baseline differs by split (equal
to the positive rate), thresholds tuned on validation may over-predict on test, and probability calibration must be
checked per period. This drift will be reported, not hidden.
