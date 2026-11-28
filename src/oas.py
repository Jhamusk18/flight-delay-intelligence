"""Stage 10 — Operational Actionability Score (OAS).

A project-specific, descriptive metric (NOT an industry standard) that estimates how much of the
observed delay was potentially within an airline's control, using BTS post-flight cause minutes.
It is computed only from POST-FLIGHT data and is never a model input or target.

Flight level (delayed flights, ArrDelay >= 15; cause minutes sum to ArrDelay):
    OAS_f = sum_c w_c * m_c,f / sum_c m_c,f           in [0, 1]
Entity level (carrier / airport / route / month), minutes-weighted:
    OAS_e = sum_f sum_c w_c m_c,f / sum_f sum_c m_c,f
Opportunity (combines HOW MUCH and HOW CONTROLLABLE):
    controllable minutes per 100 scheduled flights = 100 * sum_f sum_c w_c m_c,f / flights_e

Weights (primary scenario) and rationale:
    Carrier delay             1.00  maintenance, crew, cleaning, fuelling, baggage: airline-run
    Late-arriving aircraft    0.50  propagated delay; root cause may be airline (tight rotations) or
                                    external (upstream weather/ATC). BTS does not say which -> half.
    NAS                       0.00  air-traffic system, airport operations, non-extreme weather
    Weather                   0.00  extreme weather
    Security                  0.00  TSA / security events
Sensitivity scenarios: strict (late aircraft 0), broad (late aircraft 1.0, NAS 0.25). Rankings
across scenarios are compared with Spearman correlation; conclusions that flip are not reported
as findings.
Limitations: BTS cause codes are self-reported by carriers; minutes are attributed, not measured;
cancellations have no cause minutes (cancellation codes are summarised separately).
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import viz
from common import FIG, MODEL_DIR, REPORTS, ROOT, save_json
from eda import CARRIER_NAMES

OUT = REPORTS / "stage10"
CAUSES = ["CarrierDelay", "LateAircraftDelay", "NASDelay", "WeatherDelay", "SecurityDelay"]
SCENARIOS = {"primary": [1.0, 0.5, 0.0, 0.0, 0.0], "strict": [1.0, 0.0, 0.0, 0.0, 0.0], "broad": [1.0, 1.0, 0.25, 0.0, 0.0]}


def entity_table(df, key, w, min_flights):
    g = df.groupby(key, observed=True)
    flights = g.size()
    delayed = df[df.y_delay15 == 1]
    mins = delayed.groupby(key, observed=True)[CAUSES].sum()
    ctrl = (mins * w).sum(1)
    t = pd.DataFrame({"flights": flights, "delay15_rate": g.y_delay15.mean(), "delay_minutes": mins.sum(1),
                      "controllable_minutes": ctrl})
    t["oas"] = t.controllable_minutes / t.delay_minutes
    t["controllable_min_per_100_flights"] = 100 * t.controllable_minutes / t.flights
    t["external_min_per_100_flights"] = 100 * (t.delay_minutes - t.controllable_minutes) / t.flights
    for c in CAUSES:
        t[f"{c}_share"] = mins[c] / t.delay_minutes
    return t[t.flights >= min_flights]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    viz.setup()
    cols = ["FlightDate", "Reporting_Airline", "Origin", "Dest", "y_delay15"] + CAUSES
    df = pd.concat((pd.read_parquet(f, columns=cols + ["status"]) for f in
                    sorted(glob.glob(str(ROOT / "data/processed/flights_clean/part_*.parquet")))), ignore_index=True)
    df = df[df.status == "completed"].drop(columns="status")
    # Delayed flights must carry cause minutes; drop the (counted) few that do not.
    no_cause = (df.y_delay15 == 1) & df[CAUSES].isna().any(axis=1)
    n_no_cause = int(no_cause.sum())
    df = df[~no_cause]
    df["route"] = df.Origin.astype(str) + "-" + df.Dest.astype(str)
    df["month"] = df.FlightDate.dt.to_period("M").astype(str)
    w = np.array(SCENARIOS["primary"])
    d = df[df.y_delay15 == 1]
    m = d[CAUSES].to_numpy("float64")
    tot = m.sum(1)
    flight_oas = (m * w).sum(1)[tot > 0] / tot[tot > 0]      # flights whose causes sum to 0 have no defined OAS
    summary = {"definition_weights": dict(zip(CAUSES, w.tolist())), "delayed_flights": int(len(d)),
               "delayed_flights_dropped_missing_causes": n_no_cause,
               "delayed_flights_zero_cause_minutes": int((tot == 0).sum()),
               "overall_oas_minutes_weighted": round(float((m * w).sum() / m.sum()), 4),
               "flight_oas_mean": round(float(flight_oas.mean()), 4),
               "flight_oas_quantiles": {q: round(float(np.quantile(flight_oas, q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
               "share_flights_oas_ge_0_5": round(float((flight_oas >= 0.5).mean()), 4),
               "share_flights_oas_eq_0": round(float((flight_oas == 0).mean()), 4)}

    tables = {}
    for key, mn in (("Reporting_Airline", 0), ("Origin", 20_000), ("route", 3_000), ("month", 0)):
        t = entity_table(df, key, w, mn)
        if key == "Reporting_Airline":
            t.insert(0, "name", [CARRIER_NAMES.get(i, i) for i in t.index])
        t.sort_values("controllable_min_per_100_flights", ascending=False).to_csv(OUT / f"oas_by_{key.lower()}.csv")
        tables[key] = t

    # sensitivity of rankings
    sens = {}
    for key in ("Reporting_Airline", "Origin"):
        mn = 0 if key == "Reporting_Airline" else 20_000
        base = entity_table(df, key, np.array(SCENARIOS["primary"]), mn)
        for sc in ("strict", "broad"):
            alt = entity_table(df, key, np.array(SCENARIOS[sc]), mn)
            for col in ("oas", "controllable_min_per_100_flights"):
                sens[f"{key}_{sc}_{col}_spearman"] = round(float(spearmanr(base[col], alt.loc[base.index, col]).statistic), 4)
    summary["ranking_sensitivity"] = sens
    car = tables["Reporting_Airline"].sort_values("controllable_min_per_100_flights", ascending=False)
    summary["carriers_by_opportunity"] = car[["name", "flights", "delay15_rate", "oas", "controllable_min_per_100_flights"]].round(4).reset_index().to_dict("records")
    ap = tables["Origin"].sort_values("controllable_min_per_100_flights", ascending=False)
    summary["top10_airports_by_opportunity"] = ap.head(10)[["flights", "delay15_rate", "oas", "controllable_min_per_100_flights"]].round(4).reset_index().to_dict("records")
    summary["airport_oas_range"] = [round(float(ap.oas.min()), 4), round(float(ap.oas.max()), 4)]

    # link to the predictive model: OAS of actually-delayed test flights by predicted-risk decile
    pred = pd.read_parquet(MODEL_DIR / "test_predictions.parquet")
    te = pd.read_parquet(MODEL_DIR / "test.parquet", columns=["post_" + c for c in CAUSES])
    te.columns = CAUSES
    j = pd.concat([pred, te], axis=1)
    j = j[(j.y_delay15 == 1) & j[CAUSES].notna().all(axis=1)].copy()
    j["risk_decile"] = pd.qcut(pred.p_delay, 10, labels=False).loc[j.index] + 1
    dec = j.groupby("risk_decile").apply(lambda g: pd.Series({
        "delayed_flights": len(g), "oas": (g[CAUSES].to_numpy() * w).sum() / g[CAUSES].to_numpy().sum(),
        **{f"{c}_share": g[c].sum() / g[CAUSES].to_numpy().sum() for c in CAUSES}}), include_groups=False)
    dec.to_csv(OUT / "oas_by_predicted_risk_decile.csv")
    summary["oas_by_risk_decile"] = dec.oas.round(4).to_dict()
    save_json(summary, OUT / "oas_summary.json")
    print(pd.Series({k: v for k, v in summary.items() if not isinstance(v, (list, dict))}).to_string())
    print(car[["name", "delay15_rate", "oas", "controllable_min_per_100_flights"]].round(3).to_string())
    print(sens)
    print(dec.round(3).to_string())

    # figure: controllable vs external minutes per 100 flights by carrier (2-segment stacked bar)
    c = car.sort_values("controllable_min_per_100_flights")
    fig, ax = viz.plt.subplots(figsize=(8.5, 5.4))
    ax.barh(c.name, c.controllable_min_per_100_flights, color=viz.SERIES[1], height=0.65, label="potentially controllable (weighted)")
    ax.barh(c.name, c.external_min_per_100_flights, left=c.controllable_min_per_100_flights + 8, color=viz.SERIES[0],
            height=0.65, label="external / unattributable")
    for i, (cm_, o) in enumerate(zip(c.controllable_min_per_100_flights, c.oas)):
        ax.text(2, i, f"OAS {o:.2f}", va="center", fontsize=7.5, color="#ffffff")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("delay minutes per 100 scheduled flights")
    ax.legend(loc="lower right")
    ax.set_title("Where delay minutes are potentially within airline control")
    viz.subtitle(ax, "Primary OAS weights: carrier 1.0, late aircraft 0.5, NAS/weather/security 0 (2022–2023)")
    viz.save(fig, FIG / "oas_by_carrier.png")

    mo = tables["month"]
    fig, ax = viz.plt.subplots(figsize=(9, 3.4))
    x = pd.PeriodIndex(mo.index, freq="M").to_timestamp()
    ax.plot(x, mo.controllable_min_per_100_flights, color=viz.SERIES[1], marker="o", ms=3.5, label="potentially controllable")
    ax.plot(x, mo.external_min_per_100_flights, color=viz.SERIES[0], marker="o", ms=3.5, label="external")
    ax.set_ylabel("delay min per 100 flights")
    ax.legend(loc="upper left")
    ax.set_title("Controllable vs external delay minutes over time")
    viz.subtitle(ax, "Primary OAS weights; monthly, all completed flights")
    viz.save(fig, FIG / "oas_monthly.png")


if __name__ == "__main__":
    main()
