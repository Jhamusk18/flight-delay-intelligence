### Recommendations (evidence from this project's results)

Each recommendation cites the analysis it rests on. Associations are not causal effects, and the OAS weights
are assumptions (rankings were stress-tested across alternative weightings).

| # | Focus area | Recommendation | Evidence |
|---|---|---|---|
| 1 | **Late-day propagation** | Protect turn buffers and keep spare aircraft/crew for the 17:00–21:00 departure bank. | Delay rate rises from 11.9 % (05:00–08:59 departures) to 28.6 % (17:00–20:59). Late-arriving aircraft cause 38.9 % of delay minutes. Time of day is the #2 SHAP driver. |
| 2 | **Carrier-controllable delay** | Run process improvement (maintenance readiness, crew availability, ground handling) where controllable minutes are highest: JetBlue (1,580 per 100 flights), Frontier (1,314), Mesa (1,125), Allegiant (1,110), American (1,090). Track OAS monthly. | Carrier ranking by controllable minutes is stable across OAS weightings (Spearman 0.96–0.97). |
| 3 | **Don't expect forecasting to fix controllable delay** | Treat carrier-caused delays as a process problem, not a prediction problem. | Delays the model did *not* see coming are the most controllable: OAS 0.78 among delayed flights in the lowest predicted-risk tenth vs 0.52 in the highest. |
| 4 | **Airports and routes** | Prioritise ground-operations reviews at SJU, HPN, PBI, JFK and FLL (highest controllable minutes per 100 departures, ≥ 20k departures). Watch New York ↔ Florida / Puerto Rico routes (e.g. JFK–MCO, JFK–SJU, BOS–PBI: 35–36 % delayed). | `reports/stage10/oas_by_origin.csv`, `reports/analytics/routes.csv` |
| 5 | **Weather staging** | When thunder, snow or freezing precipitation is observed at the origin 2 h before departure, pre-stage reserve crews and notify passengers early. | Delay rates of 51–60 % under those conditions vs 21 % overall. Weather features carry 27 % of model attribution. DBSCAN's compound-disruption group (4.4 % of flights) is 43 % delayed. |
| 6 | **How to use the model** | Use the risk score to *rank and alert* (e.g. passenger notification, reserve staging), not as a calibrated probability. Re-calibrate and re-set the alert threshold monthly. | Test-quarter PR-AUC 0.292 vs 0.150 random. Over-prediction of 2–3 points per month and recall falling from 63 % (validation) to 33–43 % (test) under drift. |
| 7 | **Don't promise delay durations** | Communicate delay *risk*, not expected minutes. | Delay-length models do not beat a constant (best R² 0.022 among delayed flights). |
| 8 | **Data to collect next** | Obtain *planned* aircraft assignments (as known 2 h before departure). | With recorded tail numbers the model reaches PR-AUC 0.373. That is an upper bound only, because recorded tails include post-disruption swaps. |
