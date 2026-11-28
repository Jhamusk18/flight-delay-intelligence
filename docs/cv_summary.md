# CV-ready project summary

Every number below is produced by this repository (see `docs/final_report.md`). Use them as written.

**Flight Delay Risk & Operational Intelligence** | Python, XGBoost, scikit-learn, SHAP, Streamlit | (Self Project)

- Built a leakage-safe delay-risk model on **13.6M+ U.S. flights (BTS, 2022–23)** joined with **NOAA hourly weather**
  for 372 airports. Predicting 2 h before departure, XGBoost reached **PR-AUC 0.29 vs 0.15 random** on an untouched
  1.7M-flight test quarter, beating Logistic Regression and Random Forest.
- Engineered **90 leakage-safe features** (rolling airline/airport/route history, congestion, weather) and verified
  them with perturbation tests. **Found and removed a tail-number leak** that had inflated PR-AUC to 0.37.
  Benchmarked ANOVA, MI, SFS and SHAP selection; none beat the full set.
- Used **DBSCAN** to find weather-driven operating regimes, isolating a compound-disruption segment with
  **43% delays vs 21%**. Designed an **Operational Actionability Score** showing **58% of delay minutes are
  airline-controllable**, and that these are the delays the model predicts least. Delivered a 9-tab Streamlit dashboard.

### Shorter (two lines)

- Predicted flight delays 2 h ahead on 13.6M flights + NOAA weather (XGBoost PR-AUC 0.29 vs 0.15 baseline); built
  90 leakage-safe features and caught a tail-number leak.
- Used SHAP, DBSCAN and a custom Operational Actionability Score (58% of delay minutes controllable) to rank
  airline/airport priorities; shipped a Streamlit dashboard.

### Interview talking points

1. **Why PR-AUC, not accuracy:** in the test quarter, predicting "on time" for every flight scores 85% accuracy.
2. **The leakage story:** recorded tail numbers include post-disruption aircraft swaps. Flights with impossible
   negative turn buffers were 83–89% delayed. Removing those features lowered PR-AUC from 0.37 to 0.29, and that
   lower number is the honest one.
3. **Negative results reported:** feature selection did not help; DBSCAN regimes did not improve the model;
   delay *length* is not predictable 2 h ahead (R² ≈ 0.02).
4. **Drift:** the test quarter was more punctual (15% vs 23% delayed). Ranking held (ROC-AUC ~0.69), but
   calibration and recall at a fixed threshold dropped, so the model needs monthly recalibration.
