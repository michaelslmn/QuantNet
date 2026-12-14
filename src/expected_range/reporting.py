"""Read-only reporting helpers for expected high-low range ledgers."""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

from .config import ExpectedRangeSettings
from .evaluation import build_validation_bundle, validation_metrics
from .ledger import join_predictions_outcomes, read_outcomes, read_predictions


def load_ledger(settings: ExpectedRangeSettings) -> Dict[str, pd.DataFrame]:
    predictions = read_predictions(settings)
    outcomes = read_outcomes(settings)
    return {
        "predictions": predictions,
        "outcomes": outcomes,
        "joined": join_predictions_outcomes(predictions, outcomes),
    }


def matured_rows(joined: pd.DataFrame) -> pd.DataFrame:
    if joined is None or joined.empty or "joint_hit" not in joined.columns:
        return pd.DataFrame()
    return joined.loc[joined["joint_hit"].notna()].copy()


def latest_prediction(
    predictions: pd.DataFrame,
    horizon_label: str,
    *,
    as_of: Any = None,
) -> Optional[pd.Series]:
    if predictions is None or predictions.empty:
        return None
    frame = predictions.loc[predictions["horizon_label"] == str(horizon_label)].copy()
    if frame.empty:
        return None
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")
        frame = frame.loc[pd.to_datetime(frame["timestamp"], utc=True) <= cutoff]
        if frame.empty:
            return None
    frame["_stamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_values(["_stamp", "prediction_id"])
    return frame.iloc[-1]


def previous_prediction(predictions: pd.DataFrame, row: pd.Series) -> Optional[pd.Series]:
    if predictions is None or predictions.empty:
        return None
    stamp = pd.Timestamp(row["timestamp"])
    frame = predictions.loc[
        (predictions["horizon_label"] == row["horizon_label"])
        & (pd.to_datetime(predictions["timestamp"], utc=True) < stamp)
    ].copy()
    if frame.empty:
        return None
    frame["_stamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.sort_values("_stamp").iloc[-1]


def _json_object(value: Any) -> Dict[str, Any]:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return {}
    try:
        if isinstance(value, str):
            return json.loads(value)
        if isinstance(value, Mapping):
            return dict(value)
    except (TypeError, ValueError):
        return {}
    return {}


def describe_row(row: pd.Series) -> Dict[str, Any]:
    """Human-readable display values for one prediction row."""
    price = float(row["btc_price"])
    upper = float(row["upper_log"])
    lower = float(row["lower_log"])
    median = float(row["median_log"])
    return {
        "current_price": price,
        "expected_high": float(np.exp(upper) * price),
        "expected_low": float(np.exp(lower) * price),
        "expected_median": float(np.exp(median) * price),
        "range_width_pct": float(row["range_width_pct"]),
        "target_coverage": float(row["target_coverage"]),
        "confidence_pct": 100.0 * float(row["target_coverage"]),
        "calibrated": bool(row.get("calibrated", False)),
        "candidate_bounds": _json_object(row.get("candidate_bounds_json")),
        "candidate_scores": _json_object(row.get("candidate_scores_json")),
        "regime_adjustment": _json_object(row.get("regime_adjustment_json")),
    }


def validation_bundle(
    joined: pd.DataFrame, settings: ExpectedRangeSettings
) -> Dict[str, Any]:
    return build_validation_bundle(matured_rows(joined), settings)


def validation_summary(
    joined: pd.DataFrame, settings: ExpectedRangeSettings
) -> Dict[str, Any]:
    return validation_metrics(matured_rows(joined), settings)


def staleness_note(
    predictions: pd.DataFrame, data_index: pd.DatetimeIndex, horizon_label: str
) -> Optional[str]:
    row = latest_prediction(predictions, horizon_label)
    if row is None or data_index is None or len(data_index) == 0:
        return None
    origin = pd.Timestamp(row["timestamp"])
    newest = pd.Timestamp(data_index[-1])
    if origin.tzinfo is None:
        origin = origin.tz_localize("UTC")
    if newest.tzinfo is None:
        newest = newest.tz_localize("UTC")
    bars = int((newest - origin).total_seconds() // (settings_bar_minutes(data_index) * 60))
    if bars <= 0:
        return None
    return f"Ledger origin is {bars:,} bar(s) behind the newest loaded candle."


def settings_bar_minutes(data_index: pd.DatetimeIndex) -> int:
    if len(data_index) < 2:
        return 15
    delta = (data_index[1] - data_index[0]).total_seconds() / 60.0
    return max(1, int(round(delta)))
