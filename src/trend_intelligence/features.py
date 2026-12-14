"""Causal feature matrix for trend-strength forecasting.

Every column is a function of bars at or before its own row.  The lags are
positive shifts (past values), the rolling windows are right-aligned, and the
only forward-looking code in this package lives in ``targets.py``.

Two feature sets are produced:

``base``
    The eleven indicator levels, the current score/direction state, short lags and
    changes, volatility context, and clock features.  No HMM.
``regime``
    ``base`` plus the **filtered** HMM posterior probabilities (minus the last,
    reference state), the filtered state age, and the posterior entropy.  The HMM
    is fitted only on data before the origin and advanced causally, so the regime
    columns carry no future information.

The HMM probabilities are optional and never assumed to be equivalent to the
trend labels: a volatility state and a trend-strength state answer different
questions.  The walk-forward comparison in the UI is what decides whether they
help.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..volatility.targets import trailing_volatility
from .config import TrendSettings
from .context import TrendRegimeContext

BASE_INDICATOR_COLUMNS: tuple[str, ...] = (
    "adx",
    "adxr",
    "plus_di",
    "minus_di",
    "aroon_up",
    "aroon_down",
    "aroon_osc",
    "efficiency_ratio",
    "choppiness",
    "ema_separation",
    "ma_slope_atr",
    "trend_r2",
    "trend_persistence",
    "directional_strength",
    "displacement_atr",
    "atr_percent",
)

_CLOCK_COLUMNS: tuple[str, ...] = ("hour_sin", "hour_cos", "dow_sin", "dow_cos")


def _safe_percentile(series: pd.Series, window: int) -> pd.Series:
    """Causal rolling percentile rank of the current value inside its window."""
    return series.rolling(window, min_periods=window).rank(pct=True)


def build_feature_matrix(
    indicators: pd.DataFrame,
    state: pd.DataFrame,
    close: pd.Series,
    settings: TrendSettings,
    *,
    regime: Optional[TrendRegimeContext] = None,
) -> pd.DataFrame:
    """Build the ``base`` features and, when supplied, append ``regime`` columns.

    ``indicators`` must come from :func:`compute_indicators`, ``state`` from
    :func:`src.trend_intelligence.classification.label_frame`.
    """
    frame = pd.DataFrame(index=indicators.index)

    for column in BASE_INDICATOR_COLUMNS:
        if column in indicators.columns:
            frame[column] = indicators[column].astype("float64")

    frame["trend_score"] = state["trend_score"].astype("float64")
    frame["direction_vote"] = state["direction_vote"].astype("float64")
    frame["direction_confidence"] = state["direction_confidence"].astype("float64")

    # Short lags and changes.  Positive shifts only.
    for lag in (1, 4, 12, 24):
        frame[f"score_lag_{lag}"] = frame["trend_score"].shift(lag)
    for lag in (4, 12, 24):
        frame[f"score_delta_{lag}"] = frame["trend_score"] - frame["trend_score"].shift(lag)
        frame[f"adx_delta_{lag}"] = frame["adx"] - frame["adx"].shift(lag)
        frame[f"efficiency_delta_{lag}"] = (
            frame["efficiency_ratio"] - frame["efficiency_ratio"].shift(lag)
        )
    frame["vote_delta_4"] = frame["direction_vote"] - frame["direction_vote"].shift(4)

    # Volatility / range context: trailing, never forward.
    frame["trailing_vol_96"] = trailing_volatility(close, 96).astype("float64")
    for lag in (4, 24, 96):
        log_close = np.log(close.astype("float64").where(close > 0))
        frame[f"return_{lag}"] = log_close - log_close.shift(lag)
    frame["vol_percentile_96"] = _safe_percentile(frame["trailing_vol_96"], 96)
    frame["score_percentile_96"] = _safe_percentile(frame["trend_score"], 96)
    frame["adx_percentile_96"] = _safe_percentile(frame["adx"], 96)

    # Clock features are known in advance and cannot carry price information.
    index = frame.index
    if isinstance(index, pd.DatetimeIndex):
        hours = index.hour + index.minute / 60.0
        frame["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
        frame["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
        dow = index.dayofweek.astype("float64")
        frame["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        frame["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    if regime is not None and not regime.probabilities.empty:
        probs = regime.probabilities.reindex(frame.index)
        columns = list(probs.columns)
        # Drop the last state as the reference category: K probabilities plus an
        # intercept are collinear, and tree models gain nothing from the redundancy.
        if len(columns) > 1:
            columns = columns[:-1]
        for column in columns:
            frame[f"hmm_{column}"] = probs[column].astype("float64")
        age = regime.ages.reindex(frame.index).astype("float64")
        frame["hmm_log1p_age"] = np.log1p(age.clip(lower=0.0))
        frame["hmm_entropy"] = regime.entropy.reindex(frame.index).astype("float64")

    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame


def base_feature_columns(frame: pd.DataFrame) -> List[str]:
    return [c for c in frame.columns if not c.startswith("hmm_")]


def regime_feature_columns(frame: pd.DataFrame) -> List[str]:
    return list(frame.columns)


def feature_set_columns(frame: pd.DataFrame, feature_set: str) -> List[str]:
    if feature_set == "base":
        return base_feature_columns(frame)
    if feature_set == "regime":
        return regime_feature_columns(frame)
    raise ValueError(f"unknown feature set {feature_set!r}; expected 'base' or 'regime'")


def ready_mask(frame: pd.DataFrame) -> np.ndarray:
    """Rows whose features are finite.  GBMs accept NaN, but a row with no history
    at all (the first bars) must not enter training or a prediction."""
    if frame.empty:
        return np.zeros(0, dtype=bool)
    return np.isfinite(frame.to_numpy(dtype="float64")).any(axis=1)


def feature_documentation() -> pd.DataFrame:
    rows = [
        ("adx", "Wilder ADX level", "0-100", "directional movement, sign-free"),
        ("adxr", "ADX smoothed with its own lag", "0-100", "consensus of ADX"),
        ("plus_di / minus_di", "Wilder directional indicators", "0-100 each", "which side dominates"),
        ("aroon_up / aroon_down", "bars since the N-bar high/low", "0-100 each", "recency of extremes"),
        ("aroon_osc", "Aroon Up - Aroon Down", "-100..100", "directional recency"),
        ("efficiency_ratio", "forward-free Kaufman efficiency", "0-1", "net move / path"),
        ("choppiness", "Choppiness Index", "0-100", "range-bound vs directional"),
        ("ema_separation", "(EMA fast - slow) / close", "dimensionless", "structural separation"),
        ("ma_slope_atr", "EMA change per bar / ATR", "ATR units", "speed per unit risk"),
        ("trend_r2", "R^2 of log price on time", "0-1", "linearity of the path"),
        ("trend_persistence", "share of agreeing slope signs", "0-1", "how one-sided the path is"),
        ("directional_strength", "(+DI - -DI)/(+DI + -DI)", "-1..1", "direction with conviction"),
        ("displacement_atr", "net move / (ATR sqrt(h))", "ATR units", "displacement per unit risk"),
        ("score_lag_* / score_delta_*", "past score levels and changes", "0-100 / points", "state persistence"),
        ("trailing_vol_96", "trailing 96-bar realised volatility", "fraction", "volatility regime"),
        ("vol/adx/score_percentile_96", "causal rolling rank", "0-1", "relative context"),
        ("return_4/24/96", "trailing log returns", "log return", "recent direction"),
        ("hour_sin/cos, dow_sin/cos", "clock features", "-1..1", "session effects, no price info"),
        ("hmm_*", "filtered HMM posteriors, reference state dropped", "0-1", "regime context (optional)"),
        ("hmm_log1p_age", "log1p filtered state age", "bars", "regime maturity"),
        ("hmm_entropy", "posterior entropy", "nats", "regime uncertainty"),
    ]
    return pd.DataFrame(rows, columns=["feature", "definition", "unit", "role"])
