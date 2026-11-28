"""Stage 4 — Leakage-safe feature engineering.

Input : data/processed/flights_clean/part_*.parquet   (Stage 3)
Output: data/processed/features/part_*.parquet        (features + targets + split labels)
        docs/feature_dictionary.md                     (generated from FEATURES below)

THE LEAKAGE RULE
----------------
A prediction for flight f is made at t_pred(f) = scheduled departure - 2 h.
Let D(f) = the UTC calendar day containing t_pred(f).
* HISTORICAL features (anything computed from other flights' OUTCOMES) may only use
  flights whose outcome_known_utc falls on a UTC day strictly before D(f). Because
  outcome_known_utc < D(f) 00:00 UTC <= t_pred(f), nothing unknowable at t_pred leaks in.
  Cutting at day level (not at the exact minute) loses at most one day of recency in
  exchange for an implementation that is simple to audit and test.
* SCHEDULE features (timetable counts, aircraft rotation buffers) use only the published
  schedule, which is fixed well before departure; they never read an outcome column.
* WEATHER features were already joined as-of t_pred in Phase 1.
* Calendar features are deterministic functions of the scheduled date/time.
tests/test_leakage.py verifies the rule by perturbing every outcome known on/after D and
checking that no feature for flights on D changes.

Rolling windows use a dense (group x day) grid so "7 days" means 7 calendar days even when a
route has no flights on some days. Rates are shrunk toward the global prior (also lagged):
    rate = (k + m * prior) / (n + m),  m = 10
so small routes do not get extreme rates from a handful of flights.
"""
from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
IN_DIR = ROOT / "data" / "processed" / "flights_clean"
OUT_DIR = ROOT / "data" / "processed" / "features"
DICT_OUT = ROOT / "docs" / "feature_dictionary.md"

SHRINK_M = 10
BURN_IN_END = pd.Timestamp("2022-01-31")       # first 30 days: windows not yet full
SPLITS = {"train": ("2022-01-01", "2023-06-30"), "val": ("2023-07-01", "2023-09-30"),
          "test": ("2023-10-01", "2023-12-31")}

# Group definitions for historical aggregates: name -> key columns
HIST_GROUPS = {"carrier": ["Reporting_Airline"], "origin": ["Origin"], "dest": ["Dest"],
               "route": ["Origin", "Dest"]}
# (group, statistic, window_days or None=expanding)
HIST_SPEC = [
    ("carrier", "delay_rate", 7), ("carrier", "delay_rate", 30), ("carrier", "mean_delay", 7),
    ("carrier", "mean_delay", 30), ("carrier", "delay_rate", None), ("carrier", "mean_delay", None),
    ("origin", "delay_rate", 7), ("origin", "delay_rate", 30), ("origin", "mean_delay", 30),
    ("origin", "cancel_rate", 30), ("origin", "mean_taxi_out", 30),
    ("dest", "delay_rate", 7), ("dest", "delay_rate", 30), ("dest", "mean_delay", 30),
    ("dest", "cancel_rate", 30), ("dest", "mean_taxi_in", 30),
    ("route", "delay_rate", 30), ("route", "mean_delay", 30), ("route", "delay_rate", None),
    ("route", "mean_delay", None), ("route", "n_flights", 30),
]
HIST_COLS = ["Reporting_Airline", "Origin", "Dest", "outcome_known_utc", "status", "y_delay15",
             "y_arr_delay", "TaxiOut", "TaxiIn"]


@dataclass
class Feature:
    name: str
    group: str
    description: str
    basis: str  # why it is leakage-safe


FEATURES: list[Feature] = []


def reg(name, group, description, basis):
    FEATURES.append(Feature(name, group, description, basis))


# ============================================================ historical (outcome-based)
def hist_name(g, stat, w):
    return f"{g}_{stat}_{w}d" if w else f"{g}_{stat}_exp"


def daily_aggregates(hist: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per (group, UTC day on which outcomes became known) sufficient statistics."""
    h = hist.assign(day=hist.outcome_known_utc.dt.tz_convert(None).dt.floor("D"),
                    **{k: hist[k].astype(str) for k in keys})
    comp = h.status.eq("completed")
    h = h.assign(n_all=1, n_comp=comp.astype("int32"), n_canc=h.status.eq("cancelled").astype("int32"),
                 k_del=h.y_delay15.fillna(0).astype("float64"), s_delay=h.y_arr_delay.fillna(0).astype("float64"),
                 s_tout=h.TaxiOut.fillna(0).astype("float64"), n_tout=h.TaxiOut.notna().astype("int32"),
                 s_tin=h.TaxiIn.fillna(0).astype("float64"), n_tin=h.TaxiIn.notna().astype("int32"))
    stats = ["n_all", "n_comp", "n_canc", "k_del", "s_delay", "s_tout", "n_tout", "s_tin", "n_tin"]
    return h.groupby(keys + ["day"])[stats].sum().astype("float32")


def lagged_windows(daily: pd.DataFrame, keys: list[str], windows: set) -> pd.DataFrame:
    """Dense group x day grid; value at day D = sum over outcome days in [D-w, D-1]."""
    days = pd.date_range("2021-12-25", "2024-01-02", freq="D")
    groups = daily.index.droplevel("day").unique()
    if len(keys) == 1:
        full = pd.MultiIndex.from_product([groups, days], names=keys + ["day"])
    else:
        g = groups.to_frame(index=False)
        full = pd.MultiIndex.from_frame(g.merge(pd.DataFrame({"day": days}), how="cross"))
    grid = daily.reindex(full, fill_value=0)
    cs = grid.groupby(level=keys).cumsum()
    lag1 = cs.groupby(level=keys).shift(1).fillna(0)                         # through D-1
    out = {"exp": lag1}
    for w in windows:
        out[w] = lag1 - cs.groupby(level=keys).shift(1 + w).fillna(0)
    return pd.concat(out, axis=1)                                           # columns: (window, stat)


def build_history_tables(hist: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    tables = {}
    for g, keys in HIST_GROUPS.items():
        windows = {w for gg, _, w in HIST_SPEC if gg == g and w}   # only what this group uses
        tables[g] = lagged_windows(daily_aggregates(hist, keys), keys, windows)
        print(f"  history table {g}: {len(tables[g]):,} group-days")
    glob_daily = daily_aggregates(hist.assign(_all="all"), ["_all"])
    gl = lagged_windows(glob_daily, ["_all"], {7, 30}).droplevel("_all")
    return tables, gl


def stat_value(t: pd.DataFrame, stat: str, w, prior_rate, prior_mean):
    W = w if w else "exp"
    n_comp, n_all = t[(W, "n_comp")], t[(W, "n_all")]
    m = SHRINK_M
    if stat == "delay_rate":
        return (t[(W, "k_del")] + m * prior_rate) / (n_comp + m)
    if stat == "mean_delay":
        return (t[(W, "s_delay")] + m * prior_mean) / (n_comp + m)
    if stat == "cancel_rate":
        return t[(W, "n_canc")] / n_all.replace(0, np.nan)
    if stat == "mean_taxi_out":
        return t[(W, "s_tout")] / t[(W, "n_tout")].replace(0, np.nan)
    if stat == "mean_taxi_in":
        return t[(W, "s_tin")] / t[(W, "n_tin")].replace(0, np.nan)
    if stat == "n_flights":
        return n_all.astype("float64")
    raise ValueError(stat)


def history_features(flights: pd.DataFrame, tables: dict, gl: pd.DataFrame) -> pd.DataFrame:
    """Attach lagged group statistics to flights using D = UTC day of t_pred."""
    D = flights.pred_time_utc.dt.tz_convert(None).dt.floor("D")
    out = pd.DataFrame(index=flights.index)
    prior_rate = (gl[("exp", "k_del")] / gl[("exp", "n_comp")]).reindex(D).to_numpy()
    prior_mean = (gl[("exp", "s_delay")] / gl[("exp", "n_comp")]).reindex(D).to_numpy()
    for g, keys in HIST_GROUPS.items():
        idx = pd.MultiIndex.from_arrays([flights[k].astype(str) for k in keys] + [D], names=keys + ["day"])
        rows = tables[g].reindex(idx)
        for gg, stat, w in HIST_SPEC:
            if gg == g:
                v = stat_value(rows, stat, w, prior_rate, prior_mean)
                out[hist_name(g, stat, w)] = np.asarray(v, dtype="float32")
    return out


for g, stat, w in HIST_SPEC:
    span = f"previous {w} days" if w else "all prior days"
    desc = {"delay_rate": "share of completed flights with ArrDel15=1 (shrunk to global prior)",
            "mean_delay": "mean arrival delay in minutes (shrunk to global prior)",
            "cancel_rate": "share of scheduled flights cancelled",
            "mean_taxi_out": "mean taxi-out minutes (historical ground congestion)",
            "mean_taxi_in": "mean taxi-in minutes (historical ground congestion)",
            "n_flights": "number of flights with known outcomes (route activity)"}[stat]
    reg(hist_name(g, stat, w), {"carrier": "Airline", "origin": "Airport", "dest": "Airport",
                                "route": "Route"}[g], f"{g}: {desc}, {span}",
        "outcomes known before UTC day of t_pred")


# ============================================================ schedule-based (no outcomes)
def schedule_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    dep_hour = (df.CRSDepTime.astype("int32") // 100) % 24
    arr_hour = (df.CRSArrTime.astype("int32") // 100) % 24
    # Congestion: scheduled movements in the same local hour (timetable only)
    out["origin_sched_deps_hour"] = df.groupby([df.Origin.astype(str), df.FlightDate, dep_hour]).Origin.transform("size")
    arr_utc_hour = df.sched_arr_utc.dt.floor("h")
    out["dest_sched_arrs_hour"] = df.groupby([df.Dest.astype(str), arr_utc_hour]).Dest.transform("size")
    out["origin_sched_deps_day"] = df.groupby([df.Origin.astype(str), df.FlightDate]).Origin.transform("size")
    out["carrier_sched_flights_day"] = df.groupby([df.Reporting_Airline.astype(str), df.FlightDate]).Origin.transform("size")
    # Aircraft rotation from the timetable: buffer between previous leg's scheduled arrival
    # and this leg's scheduled departure (same tail number, previous leg within 24 h).
    t = df[["Tail_Number", "sched_dep_utc", "sched_arr_utc"]].dropna(subset=["Tail_Number"])
    t = t.sort_values(["Tail_Number", "sched_dep_utc"])
    prev_arr = t.groupby("Tail_Number").sched_arr_utc.shift(1)
    buf = (t.sched_dep_utc - prev_arr).dt.total_seconds() / 60
    buf = buf.where(buf.between(-60, 24 * 60))
    out["turn_buffer_min"] = buf.reindex(df.index).astype("float32")
    day = t.sched_dep_utc.dt.tz_convert(None).dt.floor("D")
    out["tail_leg_of_day"] = t.groupby([t.Tail_Number, day]).cumcount().add(1).reindex(df.index).astype("float32")
    out["first_leg_of_day"] = (out.tail_leg_of_day == 1).astype("int8")
    return out


reg("origin_sched_deps_hour", "Airport", "flights scheduled to depart the origin in the same local hour", "timetable")
reg("dest_sched_arrs_hour", "Airport", "flights scheduled to arrive at the destination in the same UTC hour", "timetable")
reg("origin_sched_deps_day", "Airport", "flights scheduled to depart the origin that day", "timetable")
reg("carrier_sched_flights_day", "Airline", "carrier's scheduled flights that day (network load)", "timetable")
reg("turn_buffer_min", "Aircraft", "minutes between previous leg's scheduled arrival and this scheduled departure (same tail)",
    "timetable + recorded tail number - EXCLUDED from headline models (tail swaps recorded after the fact; Stage 7 audit)")
reg("tail_leg_of_day", "Aircraft", "this aircraft's leg number of the (UTC) day", "timetable + recorded tail number - EXCLUDED from headline models (tail swaps recorded after the fact; Stage 7 audit)")
reg("first_leg_of_day", "Aircraft", "1 if the aircraft's first leg of the day", "timetable + recorded tail number - EXCLUDED from headline models (tail swaps recorded after the fact; Stage 7 audit)")


# ============================================================ calendar / flight
_HOL = USFederalHolidayCalendar().holidays("2021-12-01", "2024-01-31")


def calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    d = df.FlightDate
    out["month"] = d.dt.month.astype("int8")
    out["quarter"] = d.dt.quarter.astype("int8")
    out["day_of_week"] = d.dt.dayofweek.astype("int8")
    out["day_of_month"] = d.dt.day.astype("int8")
    out["is_weekend"] = (d.dt.dayofweek >= 5).astype("int8")
    out["dep_hour"] = ((df.CRSDepTime.astype("int32") // 100) % 24).astype("int8")
    out["arr_hour"] = ((df.CRSArrTime.astype("int32") // 100) % 24).astype("int8")
    for name, val, period in [("month", out.month - 1, 12), ("dow", out.day_of_week, 7), ("dep_hour", out.dep_hour, 24)]:
        out[f"{name}_sin"] = np.sin(2 * np.pi * val / period).astype("float32")
        out[f"{name}_cos"] = np.cos(2 * np.pi * val / period).astype("float32")
    hol = _HOL.values
    pos = np.searchsorted(hol, d.values)
    nxt = hol[np.clip(pos, 0, len(hol) - 1)]
    prv = hol[np.clip(pos - 1, 0, len(hol) - 1)]
    dist = np.minimum(np.abs((nxt - d.values) / np.timedelta64(1, "D")), np.abs((d.values - prv) / np.timedelta64(1, "D")))
    out["days_to_holiday"] = np.minimum(dist, 15).astype("float32")
    out["distance"] = df.Distance.astype("float32")
    out["crs_elapsed_min"] = df.CRSElapsedTime.astype("float32")
    out["overnight"] = (df.CRSArrTime < df.CRSDepTime).astype("int8")
    return out


for n_, g_, d_ in [("month", "Temporal", "month 1-12"), ("quarter", "Temporal", "quarter 1-4"),
                   ("day_of_week", "Temporal", "0=Mon..6=Sun"), ("day_of_month", "Temporal", "1-31"),
                   ("is_weekend", "Temporal", "Sat/Sun"), ("dep_hour", "Temporal", "scheduled local departure hour"),
                   ("arr_hour", "Temporal", "scheduled local arrival hour"),
                   ("month_sin", "Temporal", "cyclical month"), ("month_cos", "Temporal", "cyclical month"),
                   ("dow_sin", "Temporal", "cyclical weekday"), ("dow_cos", "Temporal", "cyclical weekday"),
                   ("dep_hour_sin", "Temporal", "cyclical hour"), ("dep_hour_cos", "Temporal", "cyclical hour"),
                   ("days_to_holiday", "Temporal", "days to nearest US federal holiday (capped 15)"),
                   ("distance", "Flight", "great-circle miles"), ("crs_elapsed_min", "Flight", "scheduled block time"),
                   ("overnight", "Flight", "scheduled arrival on next local day")]:
    reg(n_, g_, d_, "deterministic from schedule")


# ============================================================ weather (as-of t_pred)
WX_RAW = ["temp_f", "dewpoint_f", "rel_humidity", "visibility_mi", "wind_speed_mph", "wind_gust_mph",
          "precip_in", "station_pressure_inhg", "ceiling_ft", "obs_age_min"]
WX_FLAGS = ["wx_thunder", "wx_snow", "wx_freezing", "wx_rain", "wx_fog", "wx_hail", "ceiling_unlimited",
            "gusting", "wx_missing"]


def weather_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    num = lambda c: df[c].astype("float64")          # nullable -> NaN, so comparisons give False
    flag = lambda c: df[c].astype("boolean").fillna(False).astype(int)
    for p in ("o_", "d_"):
        for c in WX_RAW:
            out[p + c] = num(p + c).astype("float32")
        for c in WX_FLAGS:
            out[p + c] = flag(p + c).astype("int8")
        rad = np.deg2rad(num(p + "wind_dir_deg"))
        out[p + "wind_dir_sin"] = np.sin(rad).fillna(0).astype("float32")
        out[p + "wind_dir_cos"] = np.cos(rad).fillna(0).astype("float32")
        ceil, vis = num(p + "ceiling_ft"), num(p + "visibility_mi")
        # FAA flight categories: IFR ceiling < 1000 ft or vis < 3 mi; LIFR < 500 ft or < 1 mi
        out[p + "ifr"] = ((ceil < 1000) | (vis < 3)).astype("int8")
        out[p + "lifr"] = ((ceil < 500) | (vis < 1)).astype("int8")
        strong_wind = ((num(p + "wind_speed_mph") >= 25) | (num(p + "wind_gust_mph") >= 35)).astype(int)
        # Heuristic severity index (documented, benchmarked vs raw variables in Stage 5)
        out[p + "wx_severity"] = (2 * flag(p + "wx_thunder") + 2 * flag(p + "wx_snow") + 2 * flag(p + "wx_freezing")
                                  + out[p + "lifr"] + out[p + "ifr"] + strong_wind
                                  + (num(p + "precip_in") >= 0.1).astype(int)).astype("int8")
    return out


for p, where in (("o_", "origin"), ("d_", "destination")):
    for c in WX_RAW + WX_FLAGS + ["wind_dir_sin", "wind_dir_cos", "ifr", "lifr", "wx_severity"]:
        reg(p + c, "Weather", f"{where} {c.replace('_', ' ')} at latest observation <= t_pred", "as-of join at t_pred")


# ============================================================ assemble
KEEP_META = ["FlightDate", "Reporting_Airline", "Origin", "Dest", "sched_dep_utc", "pred_time_utc",
             "status", "is_model_row", "y_delay15", "y_arr_delay", "extreme_delay_flag",
             "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay", "CancellationCode"]


def assign_split(d: pd.Series) -> pd.Series:
    s = pd.Series("none", index=d.index)
    for name, (a, b) in SPLITS.items():
        s[d.between(a, b)] = name
    return s.astype("category")


def write_dictionary():
    lines = ["# Feature dictionary (generated by `src/features.py`)", "",
             f"{len(FEATURES)} candidate features. Leakage basis explains why each is available at "
             "t_pred = scheduled departure - 2 h.", "", "| Feature | Group | Description | Leakage basis |",
             "|---|---|---|---|"]
    lines += [f"| `{f.name}` | {f.group} | {f.description} | {f.basis} |" for f in FEATURES]
    lines += ["", "**Not features (post-flight):** DepDelay, TaxiOut/TaxiIn of the flight itself, ArrDelay, "
              "delay-cause minutes, cancellation code. Delay causes are carried with a `post_` prefix for the OAS only."]
    DICT_OUT.write_text("\n".join(lines) + "\n")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parts = sorted(glob.glob(str(IN_DIR / "part_*.parquet")))
    print("loading outcome history ...")
    hist = pd.concat((pd.read_parquet(f, columns=HIST_COLS) for f in parts), ignore_index=True)
    tables, gl = build_history_tables(hist)
    del hist
    sched_cols = ["Origin", "Dest", "Reporting_Airline", "FlightDate", "CRSDepTime", "CRSArrTime",
                  "Tail_Number", "sched_dep_utc", "sched_arr_utc"]
    print("schedule features ...")
    sch_src = pd.concat((pd.read_parquet(f, columns=sched_cols) for f in parts), ignore_index=True)
    sched = schedule_features(sch_src)
    lengths = [len(pd.read_parquet(f, columns=["Origin"])) for f in parts]
    del sch_src
    start = 0
    for f, n in zip(parts, lengths):
        df = pd.read_parquet(f)
        feats = pd.concat([calendar_features(df), sched.iloc[start:start + n].set_axis(df.index),
                           history_features(df, tables, gl), weather_features(df)], axis=1)
        start += n
        meta = df[KEEP_META].rename(columns={c: f"post_{c}" for c in
                                             ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay",
                                              "LateAircraftDelay", "CancellationCode"]})
        meta["split"] = assign_split(df.FlightDate)
        meta["burn_in"] = df.FlightDate <= BURN_IN_END
        out = pd.concat([meta, feats], axis=1)
        out.to_parquet(OUT_DIR / Path(f).name, index=False)
        print(f"{Path(f).name}: {out.shape}")
    write_dictionary()
    print(f"{len(FEATURES)} features; dictionary -> {DICT_OUT}")


if __name__ == "__main__":
    main()
