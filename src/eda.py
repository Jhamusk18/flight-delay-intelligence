"""Stage 2 — Exploratory Data Analysis on ALL 13.57 M flights (aggregates, not samples).

Outputs: reports/figures/eda_*.png, reports/eda/eda_summary.json, reports/eda/*.csv
Every statement in docs/stage2_eda.md is taken from these files.
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd

import viz
from common import FIG, REPORTS, ROOT, save_json

OUT = REPORTS / "eda"
COLS = ["FlightDate", "Reporting_Airline", "Origin", "Dest", "CRSDepTime", "status", "y_delay15", "y_arr_delay",
        "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay", "CancellationCode",
        "o_wx_thunder", "o_wx_snow", "o_wx_freezing", "o_visibility_mi", "o_ceiling_ft", "o_wind_speed_mph",
        "o_wind_gust_mph", "o_wx_fog", "o_wx_rain", "d_wx_thunder", "d_wx_snow"]
CARRIER_NAMES = {"WN": "Southwest", "DL": "Delta", "AA": "American", "OO": "SkyWest", "UA": "United",
                 "YX": "Republic", "MQ": "Envoy", "B6": "JetBlue", "9E": "Endeavor", "AS": "Alaska",
                 "OH": "PSA", "NK": "Spirit", "F9": "Frontier", "G4": "Allegiant", "HA": "Hawaiian",
                 "QX": "Horizon", "YV": "Mesa", "G7": "GoJet"}


def load() -> pd.DataFrame:
    parts = sorted(glob.glob(str(ROOT / "data/processed/flights_clean/part_*.parquet")))
    return pd.concat((pd.read_parquet(f, columns=COLS) for f in parts), ignore_index=True)


def main():
    viz.setup()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    c = df[df.status == "completed"].copy()
    c["ym"] = c.FlightDate.dt.to_period("M")
    s = {"flights_total": len(df), "flights_completed": len(c),
         "cancel_rate": round(float((df.status == "cancelled").mean()), 4),
         "divert_rate": round(float((df.status == "diverted").mean()), 4),
         "delay15_rate": round(float(c.y_delay15.mean()), 4),
         "mean_arr_delay_all": round(float(c.y_arr_delay.mean()), 2),
         "median_arr_delay_all": float(c.y_arr_delay.median()),
         "mean_arr_delay_if_delayed": round(float(c.loc[c.y_delay15 == 1, "y_arr_delay"].mean()), 2),
         "median_arr_delay_if_delayed": float(c.loc[c.y_delay15 == 1, "y_arr_delay"].median())}

    # 1. Monthly delay rate (24 months) with split shading
    m = c.groupby("ym").agg(rate=("y_delay15", "mean"), flights=("y_delay15", "size"),
                            mean_if_delayed=("y_arr_delay", lambda x: x[x >= 15].mean()))
    m.to_csv(OUT / "monthly.csv")
    fig, ax = viz.plt.subplots(figsize=(9, 3.6))
    x = m.index.to_timestamp()
    ax.axvspan(pd.Timestamp("2023-07-01"), pd.Timestamp("2023-09-30"), color="#f2f2f2", lw=0)
    ax.axvspan(pd.Timestamp("2023-10-01"), pd.Timestamp("2023-12-31"), color="#e8f0fb", lw=0)
    ax.plot(x, m.rate, color=viz.SERIES[0], marker="o", ms=4)
    ax.text(pd.Timestamp("2023-07-05"), m.rate.max() * 1.02, "validation", fontsize=8, color=viz.TEXT2)
    ax.text(pd.Timestamp("2023-10-05"), m.rate.max() * 1.02, "test", fontsize=8, color=viz.TEXT2)
    viz.pct(ax)
    ax.set_ylim(0, m.rate.max() * 1.12)
    ax.set_title("Share of flights arriving 15+ min late, by month")
    viz.subtitle(ax, "All completed U.S. domestic flights, 2022–2023 (BTS)")
    viz.save(fig, FIG / "eda_monthly_delay_rate.png")

    # 2. Average delay length when delayed, by month (separate chart: no dual axis)
    fig, ax = viz.plt.subplots(figsize=(9, 3.2))
    ax.bar(x, m.mean_if_delayed, width=20, color=viz.SERIES[1])
    ax.set_ylabel("minutes")
    ax.set_title("Average arrival delay of delayed flights, by month")
    viz.subtitle(ax, "Flights with ArrDelay ≥ 15 min")
    viz.save(fig, FIG / "eda_monthly_delay_minutes.png")

    # 3. Departure hour
    c["dep_hour"] = (c.CRSDepTime.astype(int) // 100) % 24
    h = c.groupby("dep_hour").agg(rate=("y_delay15", "mean"), flights=("y_delay15", "size"))
    h.to_csv(OUT / "by_hour.csv")
    fig, ax = viz.plt.subplots(figsize=(9, 3.4))
    ax.bar(h.index, h.rate, color=viz.SERIES[0], width=0.8)
    viz.pct(ax)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("scheduled departure hour (local)")
    ax.set_title("Delay risk builds through the day")
    viz.subtitle(ax, "Share of flights 15+ min late by scheduled departure hour")
    viz.save(fig, FIG / "eda_delay_by_hour.png")
    s["delay_rate_dep_05_08"] = round(float(c.loc[c.dep_hour.between(5, 8), "y_delay15"].mean()), 4)
    s["delay_rate_dep_17_20"] = round(float(c.loc[c.dep_hour.between(17, 20), "y_delay15"].mean()), 4)

    # 4. Day of week
    dw = c.groupby(c.FlightDate.dt.dayofweek).y_delay15.mean()
    dw.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dw.to_csv(OUT / "by_dow.csv")

    # 5. Carriers
    cr = c.groupby("Reporting_Airline", observed=True).agg(rate=("y_delay15", "mean"), flights=("y_delay15", "size"),
                                                          mean_delay=("y_arr_delay", "mean")).sort_values("rate")
    cr["name"] = [CARRIER_NAMES.get(i, i) for i in cr.index]
    cr.to_csv(OUT / "by_carrier.csv")
    fig, ax = viz.plt.subplots(figsize=(7.5, 5))
    ax.barh(cr.name, cr.rate, color=viz.SERIES[0], height=0.65)
    ax.axvline(c.y_delay15.mean(), color=viz.TEXT2, lw=1, ls="--")
    ax.text(c.y_delay15.mean(), len(cr) - 0.3, " all flights", fontsize=8, color=viz.TEXT2)
    viz.pct(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.set_title("Delay rate by airline")
    viz.subtitle(ax, "Share of completed flights 15+ min late, 2022–2023")
    viz.save(fig, FIG / "eda_delay_by_carrier.png")

    # 6. Top-25 airports by volume
    ap = c.groupby("Origin", observed=True).agg(rate=("y_delay15", "mean"), flights=("y_delay15", "size"))
    ap.to_csv(OUT / "by_origin_airport.csv")
    top = ap.nlargest(25, "flights").sort_values("rate")
    fig, ax = viz.plt.subplots(figsize=(7.5, 6.2))
    ax.barh(top.index.astype(str), top.rate, color=viz.SERIES[0], height=0.65)
    viz.pct(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.set_title("Departure-airport delay rate, 25 busiest airports")
    viz.subtitle(ax, "Share of departing flights arriving 15+ min late")
    viz.save(fig, FIG / "eda_delay_by_airport.png")

    # 7. Delay causes (share of delay minutes) — bar, not pie
    causes = ["CarrierDelay", "LateAircraftDelay", "NASDelay", "WeatherDelay", "SecurityDelay"]
    labels = ["Carrier", "Late-arriving aircraft", "NAS (air traffic system)", "Weather", "Security"]
    mins = c.loc[c.y_delay15 == 1, causes].sum()
    share = (mins / mins.sum()).values
    s["cause_minutes_share"] = dict(zip(labels, np.round(share, 4)))
    fig, ax = viz.plt.subplots(figsize=(7.5, 3.2))
    order = np.argsort(share)
    ax.barh(np.array(labels)[order], share[order], color=viz.SERIES[0], height=0.6)
    for i, v in enumerate(share[order]):
        ax.text(v + 0.005, i, f"{v:.1%}", va="center", fontsize=8.5, color=viz.TEXT)
    viz.pct(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, share.max() * 1.18)
    ax.set_title("What delay minutes are attributed to")
    viz.subtitle(ax, "BTS cause codes, share of delay minutes on flights 15+ min late")
    viz.save(fig, FIG / "eda_delay_causes.png")

    # 8. Delay distribution (completed flights)
    fig, ax = viz.plt.subplots(figsize=(9, 3.4))
    bins = np.arange(-60, 301, 5)
    ax.hist(c.y_arr_delay.clip(-60, 300), bins=bins, color=viz.SERIES[0], rwidth=0.85)
    ax.set_yscale("log")
    ax.axvline(15, color=viz.TEXT2, lw=1, ls="--")
    ax.text(17, ax.get_ylim()[1] * 0.3, "15-min threshold", fontsize=8, color=viz.TEXT2)
    ax.set_xlabel("arrival delay (minutes; clipped to −60…300 for display)")
    ax.set_title("Most flights arrive early; a long tail arrives very late")
    viz.subtitle(ax, "Distribution of arrival delay, log scale")
    viz.save(fig, FIG / "eda_delay_distribution.png")

    # 9. Weather at origin (at prediction time) vs delay rate
    conds = {"All flights": c.y_delay15.notna(),
             "Thunderstorm": c.o_wx_thunder.astype(bool), "Snow / ice": c.o_wx_snow.astype(bool),
             "Freezing precip.": c.o_wx_freezing.astype(bool),
             "Visibility < 1 mi": c.o_visibility_mi < 1, "Ceiling < 500 ft": c.o_ceiling_ft < 500,
             "Wind ≥ 25 mph": c.o_wind_speed_mph >= 25, "Fog / mist": c.o_wx_fog.astype(bool),
             "Rain / drizzle": c.o_wx_rain.astype(bool)}
    w = pd.DataFrame({k: {"flights": int(v.sum()), "rate": float(c.loc[v, "y_delay15"].mean())} for k, v in conds.items()}).T
    w.to_csv(OUT / "by_origin_weather.csv")
    ws = w.sort_values("rate")
    fig, ax = viz.plt.subplots(figsize=(7.5, 3.8))
    colors = [viz.NEUTRAL if i == "All flights" else viz.SERIES[0] for i in ws.index]
    ax.barh(ws.index, ws.rate, color=colors, height=0.6)
    for i, (r, n) in enumerate(zip(ws.rate, ws.flights)):
        ax.text(r + 0.005, i, f"{r:.0%}  (n={int(n):,})", va="center", fontsize=8, color=viz.TEXT)
    viz.pct(ax, "x")
    ax.set_xlim(0, ws.rate.max() * 1.45)
    ax.grid(axis="y", visible=False)
    ax.set_title("Delay rate under origin weather observed 2 h before departure")
    viz.subtitle(ax, "Associations, not causal effects; conditions overlap")
    viz.save(fig, FIG / "eda_weather_conditions.png")

    s["cancellation_code_share"] = (df.loc[df.status == "cancelled", "CancellationCode"].value_counts(normalize=True)
                                    .round(4).to_dict())
    s["best_month"] = str(m.rate.idxmin()); s["worst_month"] = str(m.rate.idxmax())
    s["best_month_rate"] = round(float(m.rate.min()), 4); s["worst_month_rate"] = round(float(m.rate.max()), 4)
    s["dow_rates"] = dw.round(4).to_dict()
    s["carrier_rate_range"] = [round(float(cr.rate.min()), 4), round(float(cr.rate.max()), 4)]
    s["best_carrier"] = cr.name.iloc[0]; s["worst_carrier"] = cr.name.iloc[-1]
    save_json(s, OUT / "eda_summary.json")
    print(pd.Series(s).to_string())


if __name__ == "__main__":
    main()
