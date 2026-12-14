"""Causal volatility features and regime context.

Everything here is computed from observations at or before each row.  There is no
``shift(-k)``, no centred window, and no interpolation.  The target functions in
:mod:`src.volatility.targets` are the only place that looks forward, and they are
never used as model inputs.

HAR scales
----------
For 15-minute BTCUSDT the project uses 4 / 24 / 96 bars, i.e. 1h / 6h / 24h.
Each feature is the **trailing mean squared return** over its window (a per-bar
variance).  Using a mean rather than a sum keeps all three regressors in the same
unit; the regression coefficients absorb the rescaling.  This choice is recorded
in experiment metadata because a HAR fitted to sums is numerically equivalent but
not coefficient-comparable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import VolatilitySettings
from .targets import (
    build_realized_estimator_frame,
    realized_quarticity,
    squared_returns,
    trailing_variance,
    trailing_volatility,
)


@dataclass
class RegimeContext:
    """Causal HMM output attached to every bar.

    ``probabilities`` are **filtered** posteriors: the probability of each state at
    row ``t`` given observations up to ``t``.  Smoothed posteriors are never used.
    """

    probabilities: pd.DataFrame
    labels: pd.Series
    ages: pd.Series
    state_names: List[str]
    fit_start: Optional[str] = None
    fit_end: Optional[str] = None
    model_description: str = ""
    filtered_is_prefix_stable: bool = True

    def row(self, origin_idx: int) -> Dict[str, Any]:
        probs = self.probabilities.iloc[int(origin_idx)]
        return {
            "regime_label": str(self.labels.iloc[int(origin_idx)]),
            "regime_age": float(self.ages.iloc[int(origin_idx)]),
            "regime_probabilities": {str(k): float(v) for k, v in probs.items()},
            "regime_entropy": float(
                -np.sum(np.clip(probs.to_numpy(dtype="float64"), 1e-12, 1.0)
                        * np.log(np.clip(probs.to_numpy(dtype="float64"), 1e-12, 1.0)))
            ),
        }


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denom = denominator.where(denominator > 0)
    out = numerator / denom
    return out.replace([np.inf, -np.inf], np.nan)


def build_feature_frame(
    returns: pd.Series,
    settings: VolatilitySettings,
    ohlcv: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Trailing variance features used by every model and by the Timeline overlay."""
    frame = pd.DataFrame(index=returns.index)
    framed_returns = returns.astype("float64")
    frame["log_return"] = framed_returns
    frame["squared_return"] = squared_returns(framed_returns)

    for window in settings.har_windows:
        frame[f"har_{int(window)}"] = trailing_variance(framed_returns, int(window))
    lookback = int(settings.baseline_lookback)
    if f"har_{lookback}" not in frame:
        frame[f"har_{lookback}"] = trailing_variance(framed_returns, lookback)

    rv_window = int(settings.realized_vol_window)
    frame[f"trailing_var_{rv_window}"] = trailing_variance(framed_returns, rv_window)
    frame[f"trailing_vol_{rv_window}"] = trailing_volatility(framed_returns, rv_window)

    short = settings.har_windows[0]
    long = settings.har_windows[-1]
    frame["vol_ratio_short_long"] = _safe_ratio(
        frame[f"har_{int(short)}"], frame[f"har_{int(long)}"]
    )
    base = frame[f"har_{int(settings.har_windows[min(1, len(settings.har_windows) - 1)])}"]
    roll_mean = base.rolling(rv_window, min_periods=rv_window).mean()
    roll_std = base.rolling(rv_window, min_periods=rv_window).std(ddof=1)
    frame["vol_zscore"] = _safe_ratio(base - roll_mean, roll_std)
    frame["vol_percentile"] = frame[f"har_{int(short)}"].rolling(
        rv_window, min_periods=rv_window
    ).rank(pct=True)

    # Volatility of volatility (causal trailing std of trailing vol).
    vov_window = int(getattr(settings, "vol_of_vol", {}).get("window_bars", rv_window) or rv_window)
    frame[f"vol_of_vol_{vov_window}"] = frame[f"trailing_vol_{rv_window}"].rolling(
        vov_window, min_periods=vov_window
    ).std(ddof=1)

    # Asymmetry/leverage proxies: negative returns interacted with lagged magnitude.
    asym_cfg = getattr(settings, "asymmetry", {}) or {}
    for lag in asym_cfg.get("leverage_lags", [1, 4, 24]):
        lag_i = int(lag)
        neg = (framed_returns < 0).astype(float)
        frame[f"neg_ret_lag_{lag_i}"] = neg.shift(lag_i)
        frame[f"lev_{lag_i}"] = (framed_returns.abs() * neg).shift(lag_i)

    # Intraday/time features (known at bar timestamp; causal).
    intraday_cfg = getattr(settings, "intraday", {}) or {}
    idx = frame.index
    if getattr(idx, "tz", None) is not None:
        try:
            local_idx = idx.tz_convert("UTC")
        except Exception:
            local_idx = idx
    else:
        local_idx = idx
    if bool(intraday_cfg.get("include_hour", True)):
        hour = pd.Series(local_idx.hour, index=frame.index, dtype="float64")
        frame["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        frame["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    if bool(intraday_cfg.get("include_dow", False)):
        dow = pd.Series(local_idx.dayofweek, index=frame.index, dtype="float64")
        frame["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        frame["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    # Realized estimators and long-memory diagnostics from OHLCV when available.
    if ohlcv is not None and not ohlcv.empty:
        est = build_realized_estimator_frame(ohlcv.reindex(frame.index), framed_returns, settings)
        for col in est.columns:
            frame[col] = est[col]
            frame[f"{col}_trail_{rv_window}"] = est[col].rolling(
                rv_window, min_periods=rv_window
            ).mean()
        rq_window = int(getattr(settings, "realized", {}).get("quarticity_window_bars", rv_window) or rv_window)
        frame[f"realized_quarticity_{rq_window}"] = realized_quarticity(framed_returns, rq_window)

    lm_cfg = getattr(settings, "long_memory", {}) or {}
    if bool(lm_cfg.get("enabled", True)):
        sq = framed_returns ** 2
        for lag in lm_cfg.get("acf_lags", [1, 4, 24, 96]):
            lag_i = int(lag)
            # rolling corr with lagged series; causal
            frame[f"acf_sq_lag_{lag_i}"] = sq.rolling(rv_window, min_periods=rv_window).corr(sq.shift(lag_i))
    return frame


def har_matrix(frame: pd.DataFrame, settings: VolatilitySettings) -> pd.DataFrame:
    """The HAR design (without intercept); missing values are left as NaN."""
    cols = [f"har_{int(w)}" for w in settings.har_windows]
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise KeyError(f"feature frame is missing HAR columns: {missing}")
    return frame.loc[:, cols]


def regime_feature_matrix(
    frame: pd.DataFrame, regime: RegimeContext, *, include_age: bool = True
) -> pd.DataFrame:
    """Regime regressors aligned to ``frame.index``.

    The **first K-1** filtered probabilities are used, leaving the last state as the
    reference category.  Including all K probabilities plus an intercept would be
    perfectly collinear; with ridge it is estimable but the coefficients are not
    interpretable, so the reference parameterisation is the honest one.

    ``regime_age`` enters as ``log1p(age)`` because a regime that has lasted 300 bars
    should not have 300 times the leverage of one that has lasted 10.
    """
    probs = regime.probabilities.reindex(frame.index)
    cols = list(probs.columns)
    if len(cols) > 1:
        cols = cols[:-1]
    out = probs.loc[:, cols].astype("float64")
    out.columns = [f"p_{c}" for c in out.columns]
    if include_age:
        age = regime.ages.reindex(frame.index).astype("float64")
        out["log1p_regime_age"] = np.log1p(age.clip(lower=0.0))
    return out


def expansion_state(ratio: Optional[float], high: float = 1.25, low: float = 0.80) -> str:
    """Classify short-vs-long variance without claiming a directional forecast."""
    if ratio is None or not np.isfinite(ratio):
        return "unknown"
    if ratio >= float(high):
        return "expanding"
    if ratio <= float(low):
        return "contracting"
    return "stable"


def summarize_features(frame: pd.DataFrame, settings: VolatilitySettings) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for column in frame.columns:
        series = pd.to_numeric(frame[column], errors="coerce")
        valid = series.dropna()
        rows.append(
            {
                "feature": column,
                "n_valid": int(valid.size),
                "n_missing": int(series.isna().sum()),
                "mean": float(valid.mean()) if valid.size else np.nan,
                "std": float(valid.std(ddof=1)) if valid.size > 1 else np.nan,
                "min": float(valid.min()) if valid.size else np.nan,
                "max": float(valid.max()) if valid.size else np.nan,
            }
        )
    return pd.DataFrame(rows)
