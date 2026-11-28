"""Shared paths, feature lists, data loading and metric helpers for Stages 5-11."""
from __future__ import annotations

import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import FEATURES  # noqa: E402

FEAT_DIR = ROOT / "data" / "processed" / "features"
MODEL_DIR = ROOT / "data" / "processed" / "model"
ARTIFACTS = ROOT / "artifacts"            # trained models (gitignored)
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
SEED = 42

ALL_FEATURES = [f.name for f in FEATURES]
GROUP_OF = {f.name: f.group for f in FEATURES}
HIST_FEATURES = [f.name for f in FEATURES if f.basis.startswith("outcomes known")]
WEATHER_FEATURES = [f.name for f in FEATURES if f.group == "Weather"]
SCHEDULE_FEATURES = [f.name for f in FEATURES if f.basis.startswith("timetable")]
CALENDAR_FEATURES = [f.name for f in FEATURES if f.basis == "deterministic from schedule"]
# Aircraft-rotation features are built from the tail number BTS records AFTER the flight. Aircraft
# swaps made in response to disruption (often on the day) are therefore baked in: 0.6-0.8 % of
# flights have a physically impossible negative turn buffer and 83-89 % of those are delayed.
# Because the assignment time cannot be verified, they are excluded from all headline models and
# evaluated only as a labelled upper bound ("if tail assignment is known 2 h ahead").
TAIL_FEATURES = [f.name for f in FEATURES if f.group == "Aircraft"]
CONGESTION_FEATURES = [f for f in SCHEDULE_FEATURES if f not in TAIL_FEATURES]
CAUSES = ["post_CarrierDelay", "post_WeatherDelay", "post_NASDelay", "post_SecurityDelay", "post_LateAircraftDelay"]
META = ["FlightDate", "Reporting_Airline", "Origin", "Dest", "sched_dep_utc", "split", "status",
        "y_delay15", "y_arr_delay", "extreme_delay_flag"] + CAUSES


def final_features() -> list[str]:
    """Stage-5 choice minus the unverifiable tail-assignment features (leakage audit, Stage 7)."""
    sel = json.loads((REPORTS / "stage5" / "selected_features.json").read_text())["features"]
    return [f for f in sel if f not in TAIL_FEATURES]


def load_split(name: str) -> pd.DataFrame:
    return pd.read_parquet(MODEL_DIR / f"{name}.parquet")


def _clean(o):
    """Recursively convert numpy scalars and NaN/inf so the file is strict, portable JSON."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2, allow_nan=False, default=str))


@contextmanager
def timer(store: dict, key: str):
    t = time.perf_counter()
    yield
    store[key] = round(time.perf_counter() - t, 2)


def clf_metrics(y, p, threshold: float) -> dict:
    from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"pr_auc": round(average_precision_score(y, p), 4), "roc_auc": round(roc_auc_score(y, p), 4),
            "precision": round(precision_score(y, yhat, zero_division=0), 4),
            "recall": round(recall_score(y, yhat), 4), "f1": round(f1_score(y, yhat), 4),
            "threshold": round(float(threshold), 4), "positive_rate": round(float(np.mean(y)), 4),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def best_f1_threshold(y, p) -> float:
    """Threshold maximising F1 — chosen on VALIDATION only, then frozen for test."""
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    return float(th[np.nanargmax(f1[:-1])])


def reg_metrics(y, yhat) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    return {"mae": round(mean_absolute_error(y, yhat), 3), "rmse": round(float(np.sqrt(mean_squared_error(y, yhat))), 3),
            "r2": round(r2_score(y, yhat), 4), "n": int(len(y))}
