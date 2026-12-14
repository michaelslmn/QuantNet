"""Read-only reporting views for Trend Reversal Intelligence."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .config import TREND_CLASSES, TrendReversalSettings
from .features import build_feature_matrix
from .labels import detect_reversal_events
from .walk_forward import _trend_states


def _num(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def staleness(
    latest_prediction_timestamp: Any,
    last_candle_timestamp: Any,
    bar_minutes: int,
) -> Dict[str, Any]:
    if latest_prediction_timestamp is None or pd.isna(latest_prediction_timestamp):
        return {"bars_behind": None, "stale": True, "note": "no prediction ledger"}
    origin = pd.Timestamp(latest_prediction_timestamp)
    last = pd.Timestamp(last_candle_timestamp)
    if origin.tzinfo is None:
        origin = origin.tz_localize("UTC")
    if last.tzinfo is None:
        last = last.tz_localize("UTC")
    bars = int((last - origin) / pd.Timedelta(minutes=int(bar_minutes)))
    return {
        "bars_behind": max(bars, 0),
        "stale": bars > 8,
        "note": "origin timestamp vs last closed candle; outcome timestamps are separate",
    }


def directional_probabilities(row: Mapping[str, Any]) -> pd.DataFrame:
    """Four conditional transition probabilities with applicability flags.

    Each row is conditional on a *different* current trend.  Only the row that
    matches today's trend is active; these numbers are never summed together.
    """
    # A stored probability is conditional on the *origin* trend.  If the causal
    # trend has since moved, the conditional row must still describe the origin
    # that produced the number; the UI shows both states separately.
    trend = str(row.get("origin_trend", row.get("trend", "")))
    definitions = [
        ("Bullish", "Bullish -> Bearish", "prob_bullish_to_bearish"),
        ("Bearish", "Bearish -> Bullish", "prob_bearish_to_bullish"),
        ("Sideways", "Sideways -> Bullish", "prob_sideways_to_bullish"),
        ("Sideways", "Sideways -> Bearish", "prob_sideways_to_bearish"),
    ]
    rows = []
    for required, label, column in definitions:
        value = _num(row.get(column))
        rows.append(
            {
                "transition": label,
                "conditional_on_trend": required,
                "probability": value,
                "percent": value * 100.0 if np.isfinite(value) else np.nan,
                "active": trend == required,
                "note": "conditional on the stated current trend; not a competing class",
            }
        )
    return pd.DataFrame(rows)


def probability_sets(row: Mapping[str, Any]) -> Dict[str, float]:
    """The genuinely mutually exclusive distribution for the current trend."""
    values = {
        "continuation": _num(row.get("prob_continuation")),
        "to_bullish": _num(row.get("prob_to_bullish")),
        "to_bearish": _num(row.get("prob_to_bearish")),
    }
    present = [v for v in values.values() if np.isfinite(v)]
    values["sum"] = float(sum(present)) if present else float("nan")
    return values


def current_assessment(
    ohlcv: pd.DataFrame,
    settings: TrendReversalSettings,
    *,
    predictions: Optional[pd.DataFrame] = None,
    horizon: Optional[str] = None,
    model: Optional[str] = None,
    cfg: Any = None,
) -> Dict[str, Any]:
    """Causal current state plus the newest stored OOS forecast."""
    if ohlcv is None or ohlcv.empty:
        return {"available": False, "note": "no candles"}
    target_horizon = str(horizon or settings.api["default_horizon"])
    last = ohlcv.iloc[-1]
    states, strengths = _trend_states(ohlcv, settings, cfg, max(0, len(ohlcv) - 1))
    trend = str(states.iloc[-1])
    out: Dict[str, Any] = {
        "available": False,
        "as_of_timestamp": str(pd.Timestamp(ohlcv.index[-1])),
        "timestamp": str(pd.Timestamp(ohlcv.index[-1])),
        "trend": trend,
        "trend_strength": _num(strengths.iloc[-1]),
        "btc_price": _num(last.get("close")),
        "horizon_label": target_horizon,
        "horizon_bars": settings.horizon_bars.get(target_horizon),
        "note": "no out-of-sample reversal forecast exists yet; nothing is fabricated",
    }
    if predictions is None or predictions.empty:
        return out
    frame = predictions.copy()
    frame = frame[frame["horizon_label"].astype(str) == target_horizon]
    if model is not None:
        frame = frame[frame["model"].astype(str) == str(model)]
    if frame.empty:
        return out
    latest = frame.loc[frame["timestamp"].idxmax()]
    origin_trend = str(latest.get("trend", trend))
    out.update(
        {
            "available": True,
            "timestamp": str(pd.Timestamp(latest["timestamp"])),
            "origin_index": int(latest["origin_index"]),
            "origin_trend": origin_trend,
            "origin_trend_strength": _num(latest.get("trend_strength")),
            "trend_matches_origin": origin_trend == trend,
            "expected_direction": str(latest["expected_direction"]),
            "stage": str(latest["stage"]),
            "risk_class": str(latest["risk_class"]),
            "prob_continuation": _num(latest.get("prob_continuation")),
            "prob_to_bullish": _num(latest.get("prob_to_bullish")),
            "prob_to_bearish": _num(latest.get("prob_to_bearish")),
            "prob_reversal": _num(latest.get("prob_reversal")),
            # These four conditional reads are answers to different questions;
            # carry them through so the read-only views never show N/A when the
            # ledger actually stored a value.
            "prob_bullish_to_bearish": _num(latest.get("prob_bullish_to_bearish")),
            "prob_bearish_to_bullish": _num(latest.get("prob_bearish_to_bullish")),
            "prob_sideways_to_bullish": _num(latest.get("prob_sideways_to_bullish")),
            "prob_sideways_to_bearish": _num(latest.get("prob_sideways_to_bearish")),
            "model_confidence": _num(latest.get("model_confidence")),
            "model": str(latest.get("model")),
            "model_version": str(latest.get("model_version")),
            "experiment_id": str(latest.get("experiment_id")),
            "calibration_active": bool(latest.get("calibration_active", False)),
            "note": "ledger snapshot from a causal walk-forward origin, not a live prediction",
        }
    )
    return out


def forecast_matrix(predictions: pd.DataFrame, *, model: Optional[str] = None) -> pd.DataFrame:
    if predictions is None or predictions.empty:
        return pd.DataFrame()
    frame = predictions.copy()
    if model is not None:
        frame = frame[frame["model"].astype(str) == str(model)]
    columns = [
        "timestamp", "horizon_label", "horizon_bars", "trend", "expected_direction",
        "stage", "risk_class", "prob_reversal", "prob_continuation", "prob_to_bullish",
        "prob_to_bearish", "model_confidence", "trend_strength", "model", "experiment_id",
    ]
    return frame.loc[:, [c for c in columns if c in frame.columns]].sort_values(
        ["timestamp", "horizon_bars"]
    ).reset_index(drop=True)


def prediction_events_overlay(
    ohlcv: pd.DataFrame,
    predictions: pd.DataFrame,
    outcomes: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Price points for actual reversals and matured prediction outcomes."""
    if ohlcv is None or ohlcv.empty:
        return pd.DataFrame()
    frame = ohlcv.loc[:, ["close"]].copy()
    frame.index.name = "timestamp"
    frame = frame.reset_index()
    if events is not None and not events.empty:
        actual = events.loc[:, ["timestamp", "direction", "kind", "event_id"]].copy()
        actual["point_type"] = "actual reversal"
        frame = frame.merge(actual, on="timestamp", how="left")
    if outcomes is not None and not outcomes.empty:
        predicted = outcomes.loc[:, ["origin_timestamp", "direction", "warning", "event_id"]].copy()
        predicted = predicted.rename(
            columns={
                "origin_timestamp": "timestamp",
                "direction": "predicted_direction",
                "warning": "predicted_warning",
                "event_id": "matched_event_id",
            }
        )
        predicted["point_type"] = "prediction origin"
        frame = pd.concat([frame, predicted], ignore_index=True, sort=False)
    return frame.sort_values("timestamp").reset_index(drop=True)


def model_choices(predictions: pd.DataFrame) -> List[str]:
    if predictions is None or predictions.empty or "model" not in predictions:
        return []
    return sorted(str(v) for v in predictions["model"].dropna().unique())


def horizon_choices(predictions: pd.DataFrame) -> List[str]:
    if predictions is None or predictions.empty or "horizon_label" not in predictions:
        return []
    values = sorted(str(v) for v in predictions["horizon_label"].dropna().unique())
    order = {"1h": 0, "3h": 1, "6h": 2, "12h": 3, "24h": 4}
    return sorted(values, key=lambda label: order.get(label, 99))


__all__ = [
    "current_assessment",
    "directional_probabilities",
    "forecast_matrix",
    "horizon_choices",
    "model_choices",
    "prediction_events_overlay",
    "probability_sets",
    "staleness",
]
