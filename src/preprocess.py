"""Stage 3 — Data cleaning & preprocessing.

Input : data/processed/flight_weather/bts_wx_YYYY_MM.parquet   (Phase 1 merge)
Output: data/processed/flights_clean/part_YYYY_MM.parquet (all steps are row-wise,
        so months are processed independently to bound memory)
        reports/phase3/preprocessing_log.csv  (row counts affected by every step)

Each step is a small function so it can be read, tested and reported on its own.
Decisions are grounded in the Phase 1 audit (docs/phase1_data_feasibility.md):

 Step 1  Column subset + dtype downcast         -> memory (68 of 85 columns, float32)
 Step 2  Drop rule-detected anomalies           -> 8 rows with impossible values
 Step 3  Drop flights with no origin timestamp  -> XWA (no weather station / time zone)
 Step 4  Flight status + target definitions     -> targets only for completed flights
 Step 5  Outcome-availability timestamps        -> foundation of leakage-safe history
 Step 6  Weather cleaning (structural missing)  -> "no ceiling" = unlimited, gust = wind
 Step 7  Outlier review (no deletion)           -> extreme delays are real, flagged only

Why no Isolation Forest?  The audit found only 8 genuinely invalid rows, all caught by
explicit rules. The remaining "outliers" are real multi-hour delays — exactly the events
the models must learn. An unsupervised detector would delete true signal, so it is not
justified here (re-assessed if Phase 2 EDA shows otherwise).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN_DIR = ROOT / "data" / "processed" / "flight_weather"
OUT_DIR = ROOT / "data" / "processed" / "flights_clean"   # one Parquet part per month
REPORT_DIR = ROOT / "reports" / "phase3"

WX_VARS = ["temp_f", "dewpoint_f", "rel_humidity", "visibility_mi", "wind_speed_mph", "wind_dir_deg",
           "wind_dir_variable", "wind_gust_mph", "precip_in", "precip_is_trace", "station_pressure_inhg",
           "ceiling_ft", "wx_thunder", "wx_snow", "wx_freezing", "wx_rain", "wx_fog", "wx_hail", "obs_age_min"]

# PRE-FLIGHT: known when the prediction is made (schedule + identifiers)
PRE = ["FlightDate", "Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
       "Origin", "OriginState", "Dest", "DestState", "CRSDepTime", "CRSArrTime",
       "CRSElapsedTime", "Distance", "sched_dep_utc", "pred_time_utc", "origin_tz"]
# POST-FLIGHT: outcomes. Never model inputs; used for targets, OAS and *lagged* history only.
POST = ["DepDelay", "TaxiOut", "TaxiIn", "ArrDelay", "ArrDel15", "Cancelled", "CancellationCode",
        "Diverted", "ActualElapsedTime", "AirTime",
        "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
WX = [f"{p}{v}" for p in ("o_", "d_") for v in WX_VARS]

log: list[dict] = []


def record(step: str, detail: str, rows_before: int, rows_after: int, affected: int | None = None):
    log.append({"step": step, "detail": detail, "rows_before": rows_before, "rows_after": rows_after,
                "rows_affected": rows_before - rows_after if affected is None else affected})


# ---------------------------------------------------------------- Step 1
def load_subset(path: str) -> pd.DataFrame:
    cols = PRE + POST + WX
    df = pd.read_parquet(path, columns=cols)
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    df["FlightDate"] = pd.to_datetime(df.FlightDate)
    record("1_load", f"{len(cols)} columns kept, float64->float32", len(df), len(df), 0)
    return df


# ---------------------------------------------------------------- Step 2
def drop_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    completed = df.Cancelled.eq(0) & df.Diverted.eq(0)
    bad = (
        (completed & df.ArrDelay.isna())                     # completed but no arrival recorded
        | (df.CRSElapsedTime <= 0)                           # impossible scheduled duration
        | (completed & ((df.ActualElapsedTime - (df.AirTime + df.TaxiIn + df.TaxiOut)).abs() > 1))
    )
    n = len(df)
    df = df.loc[~bad].copy()
    record("2_anomalies", "completed-without-arrival | CRSElapsed<=0 | elapsed != air+taxi", n, len(df))
    return df


# ---------------------------------------------------------------- Step 3
def drop_no_timestamp(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    df = df.loc[df.sched_dep_utc.notna()].copy()
    record("3_no_timestamp", "origin without station/time zone (XWA)", n, len(df))
    return df


# ---------------------------------------------------------------- Step 4
def define_status_and_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Targets exist only for flights that arrived. Cancelled/diverted rows stay in the table
    (descriptive analytics + historical disruption features) but are excluded from training."""
    df["status"] = np.select([df.Cancelled.eq(1), df.Diverted.eq(1)], ["cancelled", "diverted"], "completed")
    df["status"] = df.status.astype("category")
    df["is_model_row"] = df.status.eq("completed")
    df["y_delay15"] = df.ArrDel15.where(df.is_model_row).astype("float32")      # classification
    df["y_arr_delay"] = df.ArrDelay.where(df.is_model_row).astype("float32")    # regression (all completed)
    n = len(df)
    record("4_targets", "model rows = completed flights; targets NaN for cancelled/diverted",
           n, n, int((~df.is_model_row).sum()))
    return df


# ---------------------------------------------------------------- Step 5
def outcome_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """When does each flight's outcome become *knowable*? Historical features may only use
    flights whose outcome_known_utc is strictly before the prediction day (see features.py).

    completed : actual arrival  = scheduled arrival + ArrDelay
    cancelled : scheduled departure (a cancellation is known no later than this)
    diverted  : scheduled arrival + 6 h (conservative: outcome settles late)
    Scheduled arrival in UTC = sched_dep_utc + CRSElapsedTime, which avoids needing the
    destination time zone and handles overnight / cross-zone flights automatically.
    """
    df["sched_arr_utc"] = df.sched_dep_utc + pd.to_timedelta(df.CRSElapsedTime.astype("float64"), unit="m")
    known = np.where(df.status.eq("completed"),
                     df.sched_arr_utc + pd.to_timedelta(df.ArrDelay.fillna(0).astype("float64"), unit="m"),
                     np.where(df.status.eq("cancelled"), df.sched_dep_utc, df.sched_arr_utc + pd.Timedelta(hours=6)))
    df["outcome_known_utc"] = pd.to_datetime(known, utc=True)
    n = len(df)
    record("5_timestamps", "sched_arr_utc and outcome_known_utc built", n, n, 0)
    return df


# ---------------------------------------------------------------- Step 6
def clean_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Separate *structural* missingness (a real state) from *true* missingness (no data).

    * ceiling_ft NaN while an observation exists  -> no BKN/OVC layer = unlimited ceiling.
      Encoded as 30,000 ft (above any operational threshold) + ceiling_unlimited flag.
    * wind_gust NaN while an observation exists    -> no gusts reported; gust := sustained wind.
    * wind_dir NaN with VRB flag / calm wind        -> left NaN; FE uses sin/cos with 0 fill.
    * No observation matched at all (obs_age NaN)   -> every weather field stays NaN; model
      pipelines impute (median + missing indicator) using TRAIN statistics only.
    """
    n = len(df)
    for p in ("o_", "d_"):
        has_obs = df[f"{p}obs_age_min"].notna()
        unlimited = has_obs & df[f"{p}ceiling_ft"].isna()
        df[f"{p}ceiling_unlimited"] = unlimited
        df.loc[unlimited, f"{p}ceiling_ft"] = 30000.0
        no_gust = has_obs & df[f"{p}wind_gust_mph"].isna()
        df[f"{p}gusting"] = has_obs & df[f"{p}wind_gust_mph"].notna()
        df.loc[no_gust, f"{p}wind_gust_mph"] = df.loc[no_gust, f"{p}wind_speed_mph"]
        df[f"{p}wx_missing"] = ~has_obs
        for b in ["wind_dir_variable", "precip_is_trace", "wx_thunder", "wx_snow", "wx_freezing",
                  "wx_rain", "wx_fog", "wx_hail"]:
            df[f"{p}{b}"] = df[f"{p}{b}"].astype("boolean").fillna(False).astype(bool)
        record("6_weather", f"{p}: unlimited ceiling encoded", n, n, int(unlimited.sum()))
        record("6_weather", f"{p}: no-gust filled with sustained wind", n, n, int(no_gust.sum()))
        record("6_weather", f"{p}: no observation matched (left NaN)", n, n, int((~has_obs).sum()))
    return df


# ---------------------------------------------------------------- Step 7
def flag_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Flag (not delete) extreme delays. Regression treatment (clip / log) is benchmarked
    in Stage 8 using TRAIN-period quantiles, never the full data."""
    df["extreme_delay_flag"] = df.y_arr_delay >= 600
    n = len(df)
    record("7_outliers", "ArrDelay >= 600 min flagged, retained", n, n, int(df.extreme_delay_flag.sum()))
    return df


def preprocess_month(path: str) -> pd.DataFrame:
    df = load_subset(path)
    df = drop_anomalies(df)
    df = drop_no_timestamp(df)
    df = define_status_and_targets(df)
    df = outcome_timestamps(df)
    df = clean_weather(df)
    df = flag_outliers(df)
    return df.sort_values("sched_dep_utc", kind="stable").reset_index(drop=True)


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    totals = {"rows": 0, "completed": 0, "cancelled": 0, "diverted": 0, "delayed": 0}
    for f in sorted(glob.glob(str(IN_DIR / "bts_wx_*.parquet"))):
        df = preprocess_month(f)
        df.to_parquet(OUT_DIR / Path(f).name.replace("bts_wx_", "part_"), index=False)
        s = df.status.value_counts()
        totals["rows"] += len(df)
        for k in ("completed", "cancelled", "diverted"):
            totals[k] += int(s.get(k, 0))
        totals["delayed"] += int(df.y_delay15.sum())
    # Aggregate the per-month log into one row per step
    lg = pd.DataFrame(log).groupby(["step", "detail"], sort=False, as_index=False).agg(
        rows_before=("rows_before", "sum"), rows_after=("rows_after", "sum"), rows_affected=("rows_affected", "sum"))
    lg.to_csv(REPORT_DIR / "preprocessing_log.csv", index=False)
    print(lg.to_string(index=False))
    print(f"\nFINAL: {totals['rows']:,} rows; completed {totals['completed']:,}, cancelled {totals['cancelled']:,}, "
          f"diverted {totals['diverted']:,}; delay15 rate {totals['delayed'] / totals['completed']:.4f}")


if __name__ == "__main__":
    main()
