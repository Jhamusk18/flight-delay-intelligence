"""Stage 9 — SHAP explainability for the final XGBoost classifier (and the delay-length model).

* Global: mean |SHAP| per feature and per feature group, on a 20,000-flight random test sample.
* Direction: Spearman correlation between a feature's value and its SHAP value
  (+ = higher value pushes risk up).
* Top-5 drivers with dependence plots.
* Local: three real test flights (highest risk, a typical flagged flight, lowest risk) with
  their largest positive and negative contributions.
SHAP explains what the MODEL uses. It does not establish that changing a feature would change
delays (no causal claim); correlated features share credit.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy.stats import spearmanr

import viz
from common import ARTIFACTS, FIG, GROUP_OF, REPORTS, SEED, load_split, save_json

OUT = REPORTS / "stage9"
UP, DOWN = "#ec4647", "#257de0"   # diverging poles: raises risk / lowers risk


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    viz.setup()
    sel = json.loads((REPORTS / "stage5/selected_features.json").read_text())["features"]
    m = xgb.XGBClassifier(); m.load_model(ARTIFACTS / "xgb_classifier.json")
    te = load_split("test")
    s = te.sample(20_000, random_state=SEED).reset_index(drop=True)
    X = s[sel]
    ex = shap.TreeExplainer(m)
    sv = ex.shap_values(X)
    base = float(np.atleast_1d(ex.expected_value)[0])

    imp = pd.DataFrame({"feature": sel, "mean_abs_shap": np.abs(sv).mean(0), "group": [GROUP_OF[f] for f in sel]})
    imp["direction_spearman"] = [spearmanr(X[f], sv[:, i], nan_policy="omit").statistic for i, f in enumerate(sel)]
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp["share_of_total"] = imp.mean_abs_shap / imp.mean_abs_shap.sum()
    imp.to_csv(OUT / "shap_global_importance.csv", index=False)
    grp = imp.groupby("group").mean_abs_shap.sum().sort_values(ascending=False)
    (grp / grp.sum()).rename("share").to_csv(OUT / "shap_group_importance.csv")
    print(imp.head(15).round(4).to_string(index=False)); print(grp / grp.sum())

    # global bar
    top = imp.head(15)[::-1]
    fig, ax = viz.plt.subplots(figsize=(7.8, 5.2))
    ax.barh(top.feature, top.mean_abs_shap, color=viz.SERIES[0], height=0.65)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean |SHAP value| (log-odds of delay)")
    ax.set_title("What the delay-risk model relies on most")
    viz.subtitle(ax, "Top 15 features, 20,000 test flights (Oct–Dec 2023)")
    viz.save(fig, FIG / "shap_global_top15.png")

    # beeswarm (shap's own renderer, readable feature names)
    viz.plt.figure()
    shap.summary_plot(sv, X, max_display=12, show=False, plot_size=(8.5, 5.5))
    viz.plt.title("SHAP summary: feature value vs. push on delay risk", loc="left", fontweight="bold", fontsize=12)
    viz.save(viz.plt.gcf(), FIG / "shap_beeswarm.png")

    # dependence plots for top-4
    fig, axes = viz.plt.subplots(1, 4, figsize=(15, 3.4))
    for ax, f in zip(axes, imp.feature.head(4)):
        i = sel.index(f)
        x = X[f].to_numpy("float64")
        ok = np.isfinite(x)
        lo, hi = np.nanpercentile(x, [0.5, 99.5])
        ok &= (x >= lo) & (x <= hi)
        ax.scatter(x[ok], sv[ok, i], s=3, alpha=0.25, color=viz.SERIES[0], linewidths=0)
        ax.axhline(0, color=viz.TEXT2, lw=0.8)
        ax.set_title(f, fontsize=10); ax.set_xlabel("feature value")
    axes[0].set_ylabel("SHAP (log-odds)")
    fig.suptitle("How the top-4 features move predicted risk", x=0.01, ha="left", fontweight="bold", color=viz.TEXT)
    viz.save(fig, FIG / "shap_dependence_top4.png")

    # local explanations
    p = m.predict_proba(X)[:, 1]
    picks = {"highest_risk": int(np.argmax(p)), "typical_flagged": int(np.argsort(np.abs(p - np.quantile(p, 0.9)))[0]),
             "lowest_risk": int(np.argmin(p))}
    local = []
    fig, axes = viz.plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, (name, i) in zip(axes, picks.items()):
        contrib = pd.Series(sv[i], index=sel)
        top6 = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:8])[::-1]
        ax.barh([f"{f} = {X.loc[i, f]:.3g}" for f in top6.index], top6.values,
                color=[UP if v > 0 else DOWN for v in top6.values], height=0.6)
        ax.axvline(0, color=viz.TEXT2, lw=0.8)
        ax.grid(axis="y", visible=False)
        row = s.loc[i]
        ax.set_title(f"{row.Reporting_Airline} {row.Origin}→{row.Dest} {row.FlightDate:%Y-%m-%d}\n"
                     f"risk {p[i]:.0%} | actual: {'delayed' if row.y_delay15 == 1 else 'on time'} ({row.y_arr_delay:+.0f} min)",
                     fontsize=9.5)
        local.append({"case": name, "carrier": row.Reporting_Airline, "route": f"{row.Origin}-{row.Dest}",
                      "date": str(row.FlightDate.date()), "predicted_risk": round(float(p[i]), 4),
                      "actual_delay_min": float(row.y_arr_delay), "base_value_logodds": round(base, 4),
                      "contributions": {f: round(float(v), 4) for f, v in top6[::-1].items()},
                      "feature_values": {f: (None if pd.isna(X.loc[i, f]) else float(X.loc[i, f])) for f in top6.index}})
    fig.suptitle("Individual explanations (red raises risk, blue lowers it; log-odds)", x=0.01, ha="left",
                 fontweight="bold", color=viz.TEXT)
    viz.save(fig, FIG / "shap_local_examples.png")

    # delay-length model (conditional) importance
    r = xgb.XGBRegressor(); r.load_model(ARTIFACTS / "xgb_reg_conditional_if_delayed.json")
    d = s[s.y_arr_delay >= 15]
    rsv = shap.TreeExplainer(r).shap_values(d[sel])
    rimp = pd.Series(np.abs(rsv).mean(0), index=sel).sort_values(ascending=False)
    rimp.rename("mean_abs_shap_minutes").to_csv(OUT / "shap_regression_conditional_importance.csv")

    save_json({"n_explained": len(s), "base_value_logodds": base, "top5": imp.head(5)[["feature", "group", "mean_abs_shap",
               "share_of_total", "direction_spearman"]].round(4).to_dict("records"),
               "group_share": (grp / grp.sum()).round(4).to_dict(), "local_examples": local,
               "regression_top5": rimp.head(5).round(3).to_dict()}, OUT / "shap_summary.json")


if __name__ == "__main__":
    main()
