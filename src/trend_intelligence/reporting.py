"""Read-only views used by the Trend Intelligence page.

Everything here is a function of persisted artefacts or of causal indicator
calculations on the candle history.  Nothing refits a model and nothing writes to
the ledger.  The separation matters for the page's honesty guarantee: a historical
forecast is read from the ledger row that was actually issued, not recomputed with
today's parameters.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import Config
from .classification import (
    category_from_score,
    category_label,
    direction_confidence,
    direction_vote,
    label_frame,
    trend_direction,
    trend_score,
)
from .config import TrendSettings
from .features import build_feature_matrix, feature_set_columns
from .indicators import compute_indicators
from .ledger import (
    ledger_meta,
    read_outcomes,
    read_predictions,
)
from .targets import DIRECTION_CLASSES, STRENGTH_CLASSES

PROBABILITY_COLUMNS: Tuple[str, ...] = (
    "prob_strengthening",
    "prob_weakening",
    "prob_stable",
    "prob_continuation",
    "prob_reversal",
    "prob_ranging",
    "prob_bear",
    "prob_neutral",
    "prob_bull",
)


def _thresholds_for_display(settings: TrendSettings, thresholds: Optional[Sequence[float]] = None) -> List[float]:
    if thresholds is not None:
        return [float(t) for t in thresholds]
    return [float(t) for t in settings.classification["thresholds"]]


def current_state(
    ohlcv: pd.DataFrame,
    settings: TrendSettings,
    *,
    thresholds: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """The latest causal assessment, with no model and no ledger dependency."""
    if ohlcv is None or ohlcv.empty:
        return {"available": False, "reason": "no candles loaded"}
    indicators = compute_indicators(ohlcv, settings)
    scores = trend_score(indicators.frame, settings)
    cuts = _thresholds_for_display(settings, thresholds)
    state = label_frame(indicators.frame, cuts, settings)
    last = state.iloc[-1]
    ind = indicators.frame.iloc[-1]
    score_value = last.get("trend_score")
    category = last.get("trend_category")
    direction = last.get("trend_direction")
    return {
        "available": bool(np.isfinite(float(score_value))) if score_value is not None else False,
        "timestamp": str(ohlcv.index[-1]),
        "price": float(ohlcv["close"].iloc[-1]),
        "trend_score": float(score_value) if score_value is not None else np.nan,
        "trend_direction": direction,
        "trend_category": category,
        "trend_label": category_label(
            category, direction, ranging_category=settings.targets["ranging_category"]
        ),
        "direction_vote": float(last.get("direction_vote", np.nan)),
        "direction_confidence": float(last.get("direction_confidence", np.nan)),
        "adx": float(ind.get("adx", np.nan)),
        "adxr": float(ind.get("adxr", np.nan)),
        "plus_di": float(ind.get("plus_di", np.nan)),
        "minus_di": float(ind.get("minus_di", np.nan)),
        "aroon_up": float(ind.get("aroon_up", np.nan)),
        "aroon_down": float(ind.get("aroon_down", np.nan)),
        "aroon_osc": float(ind.get("aroon_osc", np.nan)),
        "efficiency_ratio": float(ind.get("efficiency_ratio", np.nan)),
        "choppiness": float(ind.get("choppiness", np.nan)),
        "trend_r2": float(ind.get("trend_r2", np.nan)),
        "ema_separation": float(ind.get("ema_separation", np.nan)),
        "ma_slope_atr": float(ind.get("ma_slope_atr", np.nan)),
        "displacement_atr": float(ind.get("displacement_atr", np.nan)),
        "atr": float(ind.get("atr", np.nan)),
        "thresholds": cuts,
        "warmup_bars": int(indicators.warmup_bars),
    }


def trend_history(
    ohlcv: pd.DataFrame,
    settings: TrendSettings,
    *,
    thresholds: Optional[Sequence[float]] = None,
    tail: int = 2000,
) -> pd.DataFrame:
    indicators = compute_indicators(ohlcv, settings)
    cuts = _thresholds_for_display(settings, thresholds)
    state = label_frame(indicators.frame, cuts, settings)
    frame = pd.DataFrame(
        {
            "timestamp": state.index,
            "trend_score": state["trend_score"].to_numpy(dtype="float64"),
            "trend_direction": state["trend_direction"].astype("object"),
            "trend_category": state["trend_category"].astype("object"),
            "trend_label": state["trend_label"].astype("object"),
            "adx": indicators.frame["adx"].to_numpy(dtype="float64"),
            "plus_di": indicators.frame["plus_di"].to_numpy(dtype="float64"),
            "minus_di": indicators.frame["minus_di"].to_numpy(dtype="float64"),
            "aroon_osc": indicators.frame["aroon_osc"].to_numpy(dtype="float64"),
            "efficiency_ratio": indicators.frame["efficiency_ratio"].to_numpy(dtype="float64"),
            "close": ohlcv["close"].to_numpy(dtype="float64"),
        }
    )
    return frame.tail(int(tail)).reset_index(drop=True)


def history_and_forecast(
    ohlcv: pd.DataFrame,
    predictions: pd.DataFrame,
    settings: TrendSettings,
    *,
    model: str,
    horizon: str,
    thresholds: Optional[Sequence[float]] = None,
    history_tail: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate frames for the past (actual) and the future (forecast).

    The two frames never share a timestamp: history ends at the last candle and
    forecasts start at their origin.  Plotting code must not concatenate them into
    one continuous series.
    """
    history = trend_history(ohlcv, settings, thresholds=thresholds, tail=history_tail)
    history = history.loc[
        :, ["timestamp", "trend_score", "trend_direction", "trend_category", "trend_label", "close"]
    ]
    if predictions.empty:
        return history, pd.DataFrame(
            columns=[
                "timestamp",
                "forecast_end",
                "predicted_score",
                "interval_low",
                "interval_high",
                "predicted_direction",
                "predicted_category",
                "model",
                "horizon_label",
            ]
        )
    subset = predictions.loc[
        (predictions["model"] == model) & (predictions["horizon_label"] == horizon)
    ].copy()
    if subset.empty:
        subset = predictions.loc[predictions["horizon_label"] == horizon].copy()
    if subset.empty:
        return history, pd.DataFrame()
    subset = subset.sort_values("timestamp").tail(1)
    frame = subset.loc[
        :,
        [
            "timestamp",
            "forecast_end",
            "predicted_score",
            "interval_low",
            "interval_high",
            "predicted_direction",
            "predicted_category",
            "predicted_label",
            "model",
            "horizon_label",
            "forecast_uncertainty",
            "btc_price",
        ],
    ].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["forecast_end"] = pd.to_datetime(frame["forecast_end"], utc=True)
    return history, frame


def latest_forecast_rows(
    predictions: pd.DataFrame,
    *,
    exclude_models: Sequence[str] = ("persistence",),
) -> pd.DataFrame:
    if predictions.empty:
        return predictions.copy()
    frame = predictions.loc[~predictions["model"].isin(exclude_models)].copy()
    if frame.empty:
        frame = predictions.copy()
    frame = frame.sort_values("timestamp")
    return frame.groupby(["model", "horizon_label"], as_index=False, sort=False).tail(1)


def forecasts_at_or_before(
    predictions: pd.DataFrame, cutoff: Any
) -> pd.DataFrame:
    """Forecast rows whose *origin* (``timestamp``) is at or before ``cutoff``.

    This is the causality rule for every historical view: a forecast issued after
    the queried bar could not have been known at that bar, so it must not appear.
    A non-timestamp cutoff yields an empty frame rather than a silent epoch date.
    """
    if predictions is None or predictions.empty:
        return pd.DataFrame()
    cutoff_ts = _as_utc_timestamp(cutoff)
    if cutoff_ts is None or "timestamp" not in predictions.columns:
        return pd.DataFrame()
    origin = pd.to_datetime(predictions["timestamp"], utc=True, errors="coerce")
    return predictions.loc[origin.notna() & (origin <= cutoff_ts)].copy()


def outcomes_at_or_before(
    outcomes: pd.DataFrame, cutoff: Any
) -> pd.DataFrame:
    """Realised outcomes that had matured at or before ``cutoff``.

    A forecast's outcome belongs to its maturity time, not its origin.  Filtering
    on ``outcome_timestamp`` is what stops a future realisation from being drawn
    as if it were known when the forecast was issued.
    """
    if outcomes is None or outcomes.empty:
        return pd.DataFrame()
    cutoff_ts = _as_utc_timestamp(cutoff)
    if cutoff_ts is None or "outcome_timestamp" not in outcomes.columns:
        return pd.DataFrame()
    matured_at = pd.to_datetime(
        outcomes["outcome_timestamp"], utc=True, errors="coerce"
    )
    mask = matured_at.notna() & (matured_at <= cutoff_ts)
    if "matured" in outcomes.columns:
        mask &= outcomes["matured"].astype("boolean").fillna(False).astype(bool)
    return outcomes.loc[mask].copy()


def forecast_matrix(
    predictions: pd.DataFrame, *, model: Optional[str] = None
) -> pd.DataFrame:
    """Latest forecast per horizon, one row per horizon."""
    if predictions.empty:
        return pd.DataFrame()
    frame = predictions.copy()
    if model is not None:
        subset = frame.loc[frame["model"] == model]
        if not subset.empty:
            frame = subset
    frame = frame.sort_values("timestamp")
    latest = frame.groupby("horizon_label", as_index=False, sort=False).tail(1)
    order = {"1h": 1, "3h": 3, "6h": 6, "12h": 12, "24h": 24}
    latest = latest.assign(
        _order=latest["horizon_label"].map(order).fillna(999)
    ).sort_values("_order")
    return latest.drop(columns="_order").reset_index(drop=True)


def probability_table(row: Mapping[str, Any]) -> pd.DataFrame:
    """Mutually exclusive sets, kept separate on purpose."""
    strength = pd.DataFrame(
        {
            "outcome": ["Strengthening", "Stable", "Weakening"],
            "probability": [
                row.get("prob_strengthening"),
                row.get("prob_stable"),
                row.get("prob_weakening"),
            ],
            "set": "strength change",
        }
    )
    continuation = row.get("prob_continuation")
    direction = pd.DataFrame(
        {
            "outcome": ["Continuation", "Reversal", "Ranging"],
            "probability": [
                continuation,
                row.get("prob_reversal"),
                row.get("prob_ranging"),
            ],
            "set": "direction outcome",
        }
    )
    frame = pd.concat([strength, direction], ignore_index=True)
    frame["probability"] = pd.to_numeric(frame["probability"], errors="coerce")
    return frame


def probability_sums(row: Mapping[str, Any]) -> Dict[str, float]:
    return {
        "strength": float(
            np.nansum(
                [row.get("prob_strengthening"), row.get("prob_stable"), row.get("prob_weakening")]
            )
        ),
        "direction_outcome": float(
            np.nansum(
                [row.get("prob_continuation"), row.get("prob_reversal"), row.get("prob_ranging")]
            )
        )
        if row.get("prob_continuation") is not None
        and np.isfinite(float(row.get("prob_continuation", np.nan)))
        else float("nan"),
        "future_direction": float(
            np.nansum([row.get("prob_bear"), row.get("prob_neutral"), row.get("prob_bull")])
        ),
    }


def _as_utc_timestamp(value: Any) -> Optional[pd.Timestamp]:
    """Coerce a real timestamp, rejecting bare numbers.

    ``pd.Timestamp(251182)`` is 1970-01-01 00:00:00.000251182, so a positional
    index silently becomes a fictitious epoch date.  Every caller here deals in
    calendar timestamps, so a number is always a bug and ``None`` is honest.
    """
    if value is None:
        return None
    if isinstance(value, (bool, int, float, np.integer, np.floating)):
        return None
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(timestamp):
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    return timestamp


def staleness(latest_prediction_timestamp: Any, last_candle_timestamp: Any, bar_minutes: int) -> Dict[str, Any]:
    if latest_prediction_timestamp is None or last_candle_timestamp is None:
        return {"stale": True, "bars_behind": None, "note": "no prediction or no candle"}
    pred = _as_utc_timestamp(latest_prediction_timestamp)
    candle = _as_utc_timestamp(last_candle_timestamp)
    if pred is None or candle is None:
        return {
            "stale": True,
            "bars_behind": None,
            "prediction_timestamp": None if pred is None else str(pred),
            "last_candle": None if candle is None else str(candle),
            "note": (
                "the prediction or candle timestamp is not a real timestamp; "
                "freshness cannot be checked"
            ),
        }
    delta = candle - pred
    bars = int(delta / pd.Timedelta(minutes=int(bar_minutes)))
    if bars < 0:
        return {
            "stale": True,
            "bars_behind": bars,
            "prediction_timestamp": str(pred),
            "last_candle": str(candle),
            "note": (
                f"the last candle is {abs(bars)} bars earlier than the latest "
                "prediction; the loaded data is older than the ledger or comes "
                "from a different source"
            ),
        }
    return {
        "stale": bool(bars > 1),
        "bars_behind": bars,
        "prediction_timestamp": str(pred),
        "last_candle": str(candle),
        "note": (
            "up to date"
            if bars <= 1
            else f"the latest prediction is {bars} bars behind the last candle"
        ),
    }


def experiment_metrics_from_ledger(
    predictions: pd.DataFrame,
    outcomes: pd.DataFrame,
    settings: TrendSettings,
) -> tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Rebuild the page's tables from ledger rows (no artefacts required)."""
    from . import diagnostics as diag
    from . import evaluation as ev
    from .ledger import join_predictions_outcomes

    joined = join_predictions_outcomes(predictions, outcomes)
    return ev.evaluate_run(joined, settings), diag.conditional_diagnostics(joined, settings)


def hmm_comparison_table(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Rows that answer: did the causal HMM features add value?"""
    if comparisons is None or comparisons.empty:
        return pd.DataFrame()
    frame = comparisons.loc[
        ((comparisons["model_a"] == "lightgbm_regime") & (comparisons["model_b"] == "lightgbm"))
        | ((comparisons["model_a"] == "lightgbm_regime") & (comparisons["model_b"] == "persistence"))
    ].copy()
    return frame.reset_index(drop=True)


def coverage_summary(predictions: pd.DataFrame, outcomes: pd.DataFrame, settings: TrendSettings) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if predictions.empty:
        return pd.DataFrame(columns=["model", "horizon_label", "n_predictions", "n_matured", "meets_1000_oos"])
    matured = outcomes.groupby(["model", "horizon_label"]).size() if not outcomes.empty else {}
    for (model, label), group in predictions.groupby(["model", "horizon_label"], sort=False):
        n_matured = int(matured.get((model, label), 0)) if not outcomes.empty else 0
        rows.append(
            {
                "model": model,
                "horizon_label": label,
                "n_predictions": int(len(group)),
                "n_matured": n_matured,
                "meets_1000_oos": bool(n_matured >= 1000),
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "horizon_label"]).reset_index(drop=True)


def model_choices(predictions: pd.DataFrame) -> List[str]:
    if predictions.empty:
        return []
    return sorted(predictions["model"].dropna().unique().tolist())


def horizon_choices(predictions: pd.DataFrame, settings: TrendSettings) -> List[str]:
    configured = [h.label for h in settings.horizons]
    if predictions.empty:
        return configured
    present = set(predictions["horizon_label"].dropna().unique())
    return [h for h in configured if h in present] or configured
