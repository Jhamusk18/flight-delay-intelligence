"""Flight Delay Risk & Operational Intelligence — interactive dashboard.

Run:  streamlit run app/streamlit_app.py
Reads only the small tables in reports/ (committed), so it works without the raw data.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

R = Path(__file__).resolve().parents[1] / "reports"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
NEUTRAL, TEXT2 = "#b3b3b3", "#666666"

st.set_page_config(page_title="Flight Delay Intelligence", page_icon="✈️", layout="wide")


@st.cache_data
def csv(path, **kw):
    return pd.read_csv(R / path, **kw)


@st.cache_data
def js(path):
    return json.loads((R / path).read_text())


def style(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(size=13), hoverlabel=dict(font_size=12),
                      legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.2)")
    return fig


k = js("analytics/kpis.json")
st.title("Flight Delay Risk & Operational Intelligence")
st.caption("U.S. domestic flights, Jan 2022 – Dec 2023 · BTS On-Time Performance + NOAA hourly weather · "
           "all figures computed from the project pipeline")

c = st.columns(6)
c[0].metric("Flights analysed", f"{k['flights_total'] / 1e6:.2f} M")
c[1].metric("Arrived 15+ min late", f"{k['delay15_rate']:.1%}")
c[2].metric("Cancelled", f"{k['cancel_rate']:.1%}")
c[3].metric("Median delay when late", f"{k['median_delay_if_delayed']:.0f} min")
c[4].metric("Test PR-AUC (random = {:.2f})".format(k["test_positive_rate"]), f"{k['test_pr_auc']:.3f}")
c[5].metric("Controllable delay (OAS)", f"{k['overall_oas']:.0%}", help="Share of BTS delay minutes potentially within airline control")

tabs = st.tabs(["Overview", "Airlines", "Airports & routes", "Weather", "Operating regimes",
                "Model performance", "Explainability", "Actionability (OAS)", "Recommendations"])

with tabs[0]:
    m = csv("eda/monthly.csv")
    m["month"] = pd.PeriodIndex(m.ym, freq="M").to_timestamp()
    a, b = st.columns(2)
    f = px.line(m, x="month", y="rate", markers=True, title="Share of flights 15+ min late, by month",
                color_discrete_sequence=SERIES, hover_data={"flights": ":,"}, labels={"rate": "delay rate", "month": ""})
    f.update_yaxes(tickformat=".0%", rangemode="tozero"); a.plotly_chart(style(f), width="stretch")
    f = px.bar(m, x="month", y="mean_if_delayed", title="Average delay of late flights (minutes)", color_discrete_sequence=[SERIES[1]],
               labels={"mean_if_delayed": "minutes", "month": ""})
    b.plotly_chart(style(f), width="stretch")
    hm = csv("analytics/heatmap_dow_hour.csv")
    piv = hm.pivot(index="dow", columns="dep_hour", values="delay15_rate")
    piv.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    f = px.imshow(piv, color_continuous_scale=["#eaf2fc", "#257de0", "#0f3a6e"], aspect="auto",
                  labels=dict(x="scheduled departure hour", y="", color="delay rate"),
                  title="Delay rate by weekday × departure hour")
    f.update_coloraxes(colorbar_tickformat=".0%"); st.plotly_chart(style(f, 330), width="stretch")
    cause = js("eda/eda_summary.json")["cause_minutes_share"]
    cs = pd.Series(cause).sort_values()
    f = px.bar(x=cs.values, y=cs.index, orientation="h", title="Share of delay minutes by BTS cause", color_discrete_sequence=SERIES)
    f.update_xaxes(tickformat=".0%"); f.update_layout(yaxis_title="", xaxis_title="")
    st.plotly_chart(style(f, 300), width="stretch")

with tabs[1]:
    car = csv("stage10/oas_by_reporting_airline.csv")
    car = car.sort_values("delay15_rate")
    f = px.bar(car, x="delay15_rate", y="name", orientation="h", title="Delay rate by airline (2022–2023)",
               hover_data={"flights": ":,", "oas": ":.2f"}, color_discrete_sequence=SERIES)
    f.update_xaxes(tickformat=".0%"); f.update_layout(yaxis_title="")
    st.plotly_chart(style(f, 520), width="stretch")
    pv = csv("analytics/test_pred_vs_actual_reporting_airline.csv")
    f = go.Figure([go.Bar(name="actual", x=pv.Reporting_Airline, y=pv.actual_rate, marker_color=SERIES[0]),
                   go.Bar(name="model mean prediction", x=pv.Reporting_Airline, y=pv.predicted_rate, marker_color=SERIES[1])])
    f.update_layout(title="Test quarter: predicted vs actual delay rate by airline", barmode="group")
    f.update_yaxes(tickformat=".0%"); st.plotly_chart(style(f), width="stretch")

with tabs[2]:
    ap = csv("stage10/oas_by_origin.csv").sort_values("flights", ascending=False)
    n = st.slider("Airports (by departures)", 10, len(ap), 30)
    sub = ap.head(n).sort_values("delay15_rate")
    f = px.bar(sub, x="delay15_rate", y="Origin", orientation="h", title=f"Departure delay rate, {n} busiest airports",
               hover_data={"flights": ":,", "oas": ":.2f", "controllable_min_per_100_flights": ":.0f"}, color_discrete_sequence=SERIES)
    f.update_xaxes(tickformat=".0%"); st.plotly_chart(style(f, max(380, 18 * n)), width="stretch")
    rt = csv("analytics/routes.csv")
    st.subheader("Routes (≥ 3,000 flights)")
    q = st.text_input("Filter routes (e.g. ORD or LGA-ORD)", "")
    show = rt[rt.route.str.contains(q.upper())] if q else rt
    st.dataframe(show.round(3), width="stretch", height=380)

with tabs[3]:
    w = csv("eda/by_origin_weather.csv", index_col=0).sort_values("rate")
    f = px.bar(w, x="rate", y=w.index, orientation="h", hover_data={"flights": ":,"},
               title="Delay rate under origin weather observed 2 h before departure", color_discrete_sequence=SERIES)
    f.update_xaxes(tickformat=".0%"); f.update_layout(yaxis_title="")
    st.plotly_chart(style(f), width="stretch")
    st.caption("Associations, not causal effects. Conditions overlap (e.g. snow often co-occurs with low visibility).")
    st.image(str(R / "figures/clf_feature_group_ablation.png"), width=900, caption="Contribution of each feature group to test PR-AUC")

with tabs[4]:
    s = js("stage6/segmentation_summary.json")
    prof = csv("stage6/cluster_profiles.csv")
    st.markdown(f"**DBSCAN** chose `eps={s['chosen']['eps']:.3f}`, `min_samples={int(s['chosen']['min_samples'])}` → "
                f"**{s['n_clusters']} cluster(s)** + noise ({s['fit_noise_share']:.1%} of the fit sample). "
                f"Selection rule satisfied: **{s['qualified_by_rule']}**.")
    st.dataframe(prof.drop(columns=["top_carriers"]).round(3), width="stretch")
    st.dataframe(pd.DataFrame(s["comparison"]), width="stretch")
    st.image(str(R / "figures/dbscan_cluster_delay_rate.png"), width=900)
    st.dataframe(csv("stage6/dbscan_grid.csv"), width="stretch")

with tabs[5]:
    mc = csv("stage7/model_comparison.csv")
    st.subheader("Classification (test quarter Oct–Dec 2023, threshold chosen on validation)")
    st.dataframe(mc[["model", "test_pr_auc", "test_roc_auc", "test_precision", "test_recall", "test_f1", "test_threshold",
                     "val_pr_auc", "fit_s"]], width="stretch")
    a, b = st.columns(2)
    a.image(str(R / "figures/clf_pr_curves_test.png")); b.image(str(R / "figures/clf_confusion_xgb_test.png"))
    st.subheader("Temporal drift")
    st.dataframe(csv("stage7/temporal_drift.csv"), width="stretch")
    st.subheader("Regression")
    st.dataframe(csv("stage8/regression_comparison.csv"), width="stretch")
    st.image(str(R / "figures/reg_conditional_by_band.png"), width=900)
    st.subheader("Feature selection (training data only)")
    st.dataframe(csv("stage5/subset_comparison.csv"), width="stretch")

with tabs[6]:
    sh = csv("stage9/shap_global_importance.csv").head(15).sort_values("mean_abs_shap")
    f = px.bar(sh, x="mean_abs_shap", y="feature", color="group", orientation="h", title="Top-15 features by mean |SHAP|",
               color_discrete_sequence=px.colors.qualitative.Safe)
    st.plotly_chart(style(f, 480), width="stretch")
    st.image(str(R / "figures/shap_beeswarm.png"), width=900)
    st.image(str(R / "figures/shap_local_examples.png"), width=900)
    st.caption("SHAP describes how the model uses features. It is not evidence that changing a feature would change delays.")

with tabs[7]:
    o = js("stage10/oas_summary.json")
    st.markdown("**OAS** = share of attributed delay minutes potentially within airline control. Weights: carrier 1.0, "
                "late-arriving aircraft 0.5, NAS / weather / security 0. A project-specific metric, not an industry standard.")
    st.image(str(R / "figures/oas_by_carrier.png"), width=900)
    st.image(str(R / "figures/oas_monthly.png"), width=900)
    st.dataframe(csv("stage10/oas_by_origin.csv").round(3), width="stretch", height=360)
    st.json(o["ranking_sensitivity"])

with tabs[8]:
    p = Path(__file__).resolve().parents[1] / "docs" / "recommendations.md"
    st.markdown(p.read_text() if p.exists() else "Run the pipeline to generate recommendations.")
