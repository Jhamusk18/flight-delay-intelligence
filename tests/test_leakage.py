"""Leakage tests for Stage 4 features.

Run:  pytest -q tests/test_leakage.py      (needs data/processed/flights_clean from Stage 3)

Idea (perturbation test): if a feature for flights predicted on UTC day D were using any
outcome that becomes known on/after D, then rewriting those outcomes would change the
feature. We rewrite them drastically and require *bit-identical* features.
The positive control perturbs outcomes from day D-1 and requires features to change,
proving the test is sensitive enough to catch leakage.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import features as F  # noqa: E402

PARTS = [ROOT / "data/processed/flights_clean/part_2022_03.parquet",
         ROOT / "data/processed/flights_clean/part_2022_04.parquet"]
D = pd.Timestamp("2022-04-15")
pytestmark = pytest.mark.skipif(not all(p.exists() for p in PARTS), reason="run Stage 3 first")


@pytest.fixture(scope="module")
def data():
    df = pd.concat([pd.read_parquet(p) for p in PARTS], ignore_index=True)
    day = df.pred_time_utc.dt.tz_convert(None).dt.floor("D")
    target = df[day == D].copy()
    return df, target


def hist_feats(df, target):
    tables, gl = F.build_history_tables(df[F.HIST_COLS])
    return F.history_features(target, tables, gl)


def perturb(df, mask, seed=0):
    rng = np.random.default_rng(seed)
    p = df.copy()
    p.loc[mask, "y_delay15"] = 1 - p.loc[mask, "y_delay15"].fillna(0)
    p.loc[mask, "y_arr_delay"] = p.loc[mask, "y_arr_delay"].fillna(0) + 500
    p.loc[mask, "TaxiOut"] = p.loc[mask, "TaxiOut"].fillna(0) + 100
    p.loc[mask, "TaxiIn"] = p.loc[mask, "TaxiIn"].fillna(0) + 100
    flip = mask & (rng.random(len(p)) < 0.3)
    p["status"] = p.status.astype(str)
    p.loc[flip, "status"] = "cancelled"
    return p


def known_day(df):
    return df.outcome_known_utc.dt.tz_convert(None).dt.floor("D")


def test_history_ignores_outcomes_known_on_or_after_prediction_day(data):
    df, target = data
    base = hist_feats(df, target)
    pert = hist_feats(perturb(df, known_day(df) >= D), target)
    pd.testing.assert_frame_equal(base, pert)


def test_positive_control_previous_day_changes_features(data):
    df, target = data
    base = hist_feats(df, target)
    pert = hist_feats(perturb(df, known_day(df) == D - pd.Timedelta(days=1)), target)
    changed = (base.fillna(-1) != pert.fillna(-1)).any()
    # every 7/30-day rolling *outcome* statistic must react to yesterday's outcomes.
    # n_flights counts flights regardless of outcome, so perturbing outcomes cannot move it.
    windowed = [c for c in base.columns if c.endswith(("_7d", "_30d")) and "_n_flights_" not in c]
    assert changed[windowed].all(), changed[windowed][~changed[windowed]]


def test_schedule_features_do_not_read_outcomes(data):
    df, _ = data
    cols = ["Origin", "Dest", "Reporting_Airline", "FlightDate", "CRSDepTime", "CRSArrTime",
            "Tail_Number", "sched_dep_utc", "sched_arr_utc"]
    a = F.schedule_features(df[cols])
    b = F.schedule_features(perturb(df, pd.Series(True, index=df.index))[cols])
    pd.testing.assert_frame_equal(a, b)


def test_no_post_flight_column_is_registered_as_feature():
    banned = ("DepDelay", "TaxiOut", "TaxiIn", "ArrDelay", "ArrDel15", "CarrierDelay", "WeatherDelay",
              "NASDelay", "SecurityDelay", "LateAircraftDelay", "Cancelled", "Diverted", "post_", "y_")
    names = [f.name for f in F.FEATURES]
    assert not [n for n in names if n.startswith(banned) or n in banned]


def test_weather_observation_not_after_prediction_time():
    p = ROOT / "data/processed/features/part_2022_04.parquet"
    if not p.exists():
        pytest.skip("run Stage 4 first")
    f = pd.read_parquet(p, columns=["o_obs_age_min", "d_obs_age_min"])
    assert (f.o_obs_age_min.dropna() >= 0).all() and (f.d_obs_age_min.dropna() >= 0).all()


def test_headline_models_exclude_unverifiable_tail_features():
    """Tail numbers in BTS are recorded after the fact (aircraft swaps), so rotation features
    built from them may encode day-of decisions made after t_pred. They must stay out of the
    headline models (they are evaluated only as a labelled upper bound)."""
    import common
    if not (common.REPORTS / "stage5" / "selected_features.json").exists():
        pytest.skip("run Stage 5 first")
    assert not set(common.final_features()) & set(common.TAIL_FEATURES)
    assert set(common.TAIL_FEATURES) == {"turn_buffer_min", "tail_leg_of_day", "first_leg_of_day"}
