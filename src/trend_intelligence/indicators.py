"""Causal trend-strength indicators.

Every column produced here is a function of candles at or before its own row.
There is no ``shift(-k)``, no centred window, no forward fill and no
interpolation.  The only forward-looking functions in this package live in
:mod:`src.trend_intelligence.targets`, which is never used to build features.

Why these indicators, and why not treat them as independent
----------------------------------------------------------
ADX, ADXR, Aroon, efficiency, choppiness, moving-average slope/separation,
rolling R-squared, persistence, directional-movement strength and
displacement/ATR are all *correlated* measurements of the same latent behaviour:
how much of recent movement is directional rather than noise.  They are
therefore combined into one score with explicit weights, not counted as
independent votes.  The weights are configuration, not truth.

Reused primitives
-----------------
Wilder smoothing, EMA, ATR, true range and ADX come from :mod:`src.features`,
which already implements and tests them from first principles.  This module adds
the indicators that did not exist and masks the warm-up that ``src.features.adx``
seeds with zeros (the HMM feature pipeline is allowed to see zeros during
warm-up; a trend score must see missing values instead).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..features import adx as _project_adx
from ..features import atr as _project_atr
from ..features import ema as _project_ema
from ..features import true_range as _project_true_range
from .config import TrendSettings

#: Human-readable formula for every indicator, shown in the UI and the report.
INDICATOR_DOCS: Dict[str, str] = {
    "adx": (
        "Wilder ADX(period): DX = 100*|+DI - -DI|/(+DI + -DI), then Wilder-smoothed. "
        "Measures directional movement irrespective of sign."
    ),
    "plus_di": "Wilder +DI = 100 * smoothed(+DM) / ATR, where +DM is the positive high move.",
    "minus_di": "Wilder -DI = 100 * smoothed(-DM) / ATR, where -DM is the positive low move.",
    "adxr": "ADXR = (ADX_t + ADX_{t-period}) / 2, a lagged consensus of ADX.",
    "aroon_up": "100 * (N - bars_since_N-bar_high) / N over the last N+1 bars.",
    "aroon_down": "100 * (N - bars_since_N-bar_low) / N over the last N+1 bars.",
    "aroon_osc": "Aroon Up - Aroon Down, in [-100, 100].",
    "efficiency_ratio": (
        "|C_t - C_{t-N}| / sum_{i=1..N}|C_i - C_{i-1}| (Kaufman efficiency), in [0, 1]."
    ),
    "choppiness": (
        "100 * log10(sum TR over N / (max high - min low over N)) / log10(N); "
        "high values mean choppy, low values mean directional."
    ),
    "ema_separation": "(EMA_fast - EMA_slow) / close, signed and dimensionless.",
    "ma_slope_atr": (
        "(EMA_fast_t - EMA_fast_{t-k}) / (k * ATR_t): price movement per bar in ATR "
        "units, signed. Dividing by ATR makes it comparable across volatility regimes."
    ),
    "trend_r2": (
        "R^2 of an OLS regression of log(close) on a time index over the trailing "
        "window. 1 means a perfectly linear trend, 0 means no linear structure."
    ),
    "trend_persistence": (
        "|sum(sign(EMA_fast_t - EMA_fast_{t-1}))| / window over the trailing window: "
        "the share of bars whose slope sign agreed with the net direction."
    ),
    "directional_strength": (
        "(+DI - -DI) / (+DI + -DI), signed in [-1, 1]; the direction of directional "
        "movement, with magnitude as conviction."
    ),
    "displacement_atr": (
        "(C_t - C_{t-k}) / (ATR_t * sqrt(k)), signed.  A random walk grows like "
        "sqrt(k), so this is a horizon-free measure of net displacement per unit risk."
    ),
    "atr_percent": "ATR / close * 100, a scale context column (not a trend signal).",
}


@dataclass
class IndicatorSet:
    """Indicator matrix plus the columns that are safe to use as features."""

    frame: pd.DataFrame
    feature_columns: List[str]
    warmup_bars: int

    @property
    def index(self) -> pd.Index:
        return self.frame.index

    def ready_mask(self) -> np.ndarray:
        core = [c for c in self.frame.columns if c in _CORE_COLUMNS]
        if not core:
            return np.ones(len(self.frame), dtype=bool)
        return np.isfinite(self.frame.loc[:, core].to_numpy(dtype="float64")).all(axis=1)

    def summary(self) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        for column in self.frame.columns:
            series = pd.to_numeric(self.frame[column], errors="coerce")
            valid = series.dropna()
            rows.append(
                {
                    "indicator": column,
                    "n_valid": int(valid.size),
                    "n_missing": int(series.isna().sum()),
                    "mean": float(valid.mean()) if valid.size else np.nan,
                    "std": float(valid.std(ddof=1)) if valid.size > 1 else np.nan,
                    "min": float(valid.min()) if valid.size else np.nan,
                    "p05": float(valid.quantile(0.05)) if valid.size else np.nan,
                    "median": float(valid.median()) if valid.size else np.nan,
                    "p95": float(valid.quantile(0.95)) if valid.size else np.nan,
                    "max": float(valid.max()) if valid.size else np.nan,
                }
            )
        return pd.DataFrame(rows)


#: Columns whose finiteness defines a usable row for scoring/training.
_CORE_COLUMNS: tuple[str, ...] = (
    "adx",
    "adxr",
    "aroon_up",
    "aroon_down",
    "efficiency_ratio",
    "choppiness",
    "ema_separation",
    "ma_slope_atr",
    "trend_r2",
    "trend_persistence",
    "directional_strength",
    "displacement_atr",
)


# --------------------------------------------------------------------------------------
# Primitive causal operators (the rest come from src.features)
# --------------------------------------------------------------------------------------
def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denom = denominator.where(denominator != 0)
    return (numerator / denom).replace([np.inf, -np.inf], np.nan)


def aroon(high: pd.Series, low: pd.Series, period: int) -> tuple[pd.Series, pd.Series]:
    """Aroon Up/Down over ``period`` bars.

    ``bars_since_high`` is counted inside the trailing ``period + 1`` window that
    **ends at the current bar**, so the value at ``t`` uses ``high[t-period..t]``.
    Ties resolve to the most recent extreme (``argmax`` on the reversed window),
    which is the convention that reacts fastest and never looks forward.
    """
    period = int(period)
    window = period + 1

    def _up(values: np.ndarray) -> float:
        # values[0] is the oldest bar; argmax returns the first maximum, so reverse
        # to prefer the most recent extreme.
        position = int(np.argmax(values[::-1]))
        bars_since = position
        return 100.0 * (period - bars_since) / period

    def _down(values: np.ndarray) -> float:
        position = int(np.argmin(values[::-1]))
        bars_since = position
        return 100.0 * (period - bars_since) / period

    up = high.astype("float64").rolling(window, min_periods=window).apply(_up, raw=True)
    down = low.astype("float64").rolling(window, min_periods=window).apply(_down, raw=True)
    return up, down


def efficiency_ratio(close: pd.Series, window: int) -> pd.Series:
    """Kaufman efficiency: net move / total path length over ``window`` bars."""
    window = int(window)
    net = (close - close.shift(window)).abs()
    path = close.diff().abs().rolling(window, min_periods=window).sum()
    out = _safe_ratio(net, path)
    return out.clip(lower=0.0, upper=1.0)


def choppiness(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int
) -> pd.Series:
    """Choppiness Index in [0, 100]; higher means more range-bound."""
    period = int(period)
    tr_sum = _project_true_range(high, low, close).rolling(
        period, min_periods=period
    ).sum()
    high_max = high.rolling(period, min_periods=period).max()
    low_min = low.rolling(period, min_periods=period).min()
    span = (high_max - low_min).where(lambda s: s > 0)
    ratio = _safe_ratio(tr_sum, span)
    denominator = np.log10(float(period))
    out = 100.0 * np.log10(ratio.where(ratio > 0)) / denominator
    return out.clip(lower=0.0, upper=100.0)


def rolling_r_squared(close: pd.Series, window: int) -> pd.Series:
    """R^2 of log(close) on a time trend over the trailing window.

    Closed form with rolling sums: for ``y`` in the window and ``x = 0..w-1``,
    ``R^2 = Sxy^2 / (Sxx * Syy)``.  The time index is deterministic, so the
    regression cannot leak information; only ``y`` inside the window is used.
    """
    window = int(window)
    y = np.log(close.astype("float64").where(close > 0))
    x = np.arange(window, dtype="float64")
    x_centred = x - x.mean()
    sxx = float(np.sum(x_centred ** 2))
    if sxx <= 0:
        return pd.Series(np.nan, index=close.index, dtype="float64")

    def _sxy(values: np.ndarray) -> float:
        return float(np.dot(x_centred, values))

    sxy = y.rolling(window, min_periods=window).apply(_sxy, raw=True)
    sy = y.rolling(window, min_periods=window).sum()
    syy = (y ** 2).rolling(window, min_periods=window).sum()
    total = syy - (sy ** 2) / float(window)
    r2 = (sxy ** 2) / (sxx * total.where(total > 0))
    return r2.clip(lower=0.0, upper=1.0)


def trend_persistence(ema_fast: pd.Series, window: int) -> pd.Series:
    """Share of trailing bars whose EMA slope sign agreed with the net sign."""
    window = int(window)
    sign = np.sign(ema_fast.diff())
    net = sign.rolling(window, min_periods=window).sum().abs()
    return (net / float(window)).clip(lower=0.0, upper=1.0)


def displacement_atr(
    close: pd.Series, atr: pd.Series, window: int
) -> pd.Series:
    """Net price displacement per unit risk, scaled by ``sqrt(window)``."""
    window = int(window)
    move = close - close.shift(window)
    risk = atr * np.sqrt(float(window))
    return _safe_ratio(move, risk)


# --------------------------------------------------------------------------------------
# Master entry point
# --------------------------------------------------------------------------------------
def compute_indicators(
    ohlcv: pd.DataFrame, settings: TrendSettings
) -> IndicatorSet:
    """Compute every trend indicator on a canonical OHLCV frame.

    Parameters
    ----------
    ohlcv:
        Frame with ``open/high/low/close/volume`` and a sorted, timezone-aware
        ``DatetimeIndex``.  Nothing is downloaded or resampled.
    settings:
        Validated trend settings.

    Returns
    -------
    :class:`IndicatorSet`
    """
    for column in ("high", "low", "close"):
        if column not in ohlcv.columns:
            raise KeyError(f"compute_indicators requires column {column!r}")
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise TypeError("OHLCV index must be a DatetimeIndex")
    if not ohlcv.index.is_monotonic_increasing:
        raise ValueError("OHLCV index must be sorted ascending")

    cfg = settings.indicators
    high = ohlcv["high"].astype("float64")
    low = ohlcv["low"].astype("float64")
    close = ohlcv["close"].astype("float64")

    frame = pd.DataFrame(index=ohlcv.index)
    frame["close"] = close

    atr_period = int(cfg["atr_period"])
    atr_series = _project_atr(high, low, close, atr_period)
    frame["atr"] = atr_series
    frame["atr_percent"] = 100.0 * _safe_ratio(atr_series, close)

    # -- directional movement (Wilder) ----------------------------------------
    adx_period = int(cfg["adx_period"])
    adx_raw, plus_di, minus_di = _project_adx(high, low, close, adx_period)
    # src.features fills the warm-up with zeros.  A trend score must distinguish
    # "no trend yet" from "not enough bars", so the warm-up is masked explicitly.
    warm = np.arange(len(frame)) < 2 * adx_period
    for name, series in (("adx", adx_raw), ("plus_di", plus_di), ("minus_di", minus_di)):
        values = series.astype("float64").copy()
        values.iloc[warm] = np.nan
        frame[name] = values
    frame["adxr"] = (
        (frame["adx"] + frame["adx"].shift(int(cfg["adxr_period"]))) / 2.0
    )

    # -- Aroon ----------------------------------------------------------------
    aroon_up, aroon_down = aroon(high, low, int(cfg["aroon_period"]))
    frame["aroon_up"] = aroon_up
    frame["aroon_down"] = aroon_down
    frame["aroon_osc"] = aroon_up - aroon_down

    # -- efficiency / choppiness ----------------------------------------------
    frame["efficiency_ratio"] = efficiency_ratio(close, int(cfg["efficiency_window"]))
    frame["choppiness"] = choppiness(high, low, close, int(cfg["choppiness_period"]))

    # -- moving averages ------------------------------------------------------
    ema_fast = _project_ema(close, int(cfg["ema_fast"]))
    ema_slow = _project_ema(close, int(cfg["ema_slow"]))
    frame["ema_fast"] = ema_fast
    frame["ema_slow"] = ema_slow
    frame["ema_separation"] = _safe_ratio(ema_fast - ema_slow, close)
    lookback = int(cfg["slope_lookback"])
    frame["ma_slope_atr"] = _safe_ratio(
        (ema_fast - ema_fast.shift(lookback)) / float(lookback), atr_series
    )

    # -- linearity / persistence ----------------------------------------------
    frame["trend_r2"] = rolling_r_squared(close, int(cfg["r2_window"]))
    frame["trend_persistence"] = trend_persistence(
        ema_fast, int(cfg["persistence_window"])
    )

    # -- directional balance / displacement -----------------------------------
    frame["directional_strength"] = _safe_ratio(
        frame["plus_di"] - frame["minus_di"],
        frame["plus_di"] + frame["minus_di"],
    ).clip(lower=-1.0, upper=1.0)
    frame["displacement_atr"] = displacement_atr(
        close, atr_series, int(cfg["displacement_window"])
    )

    # -- bookkeeping ----------------------------------------------------------
    feature_columns = [c for c in frame.columns if c not in {"close", "atr"}]
    warmup = max(
        int(cfg["adx_period"]) * 2 + int(cfg["adxr_period"]),
        int(cfg["aroon_period"]) + 1,
        int(cfg["ema_slow"]),
        int(cfg["r2_window"]),
        int(cfg["persistence_window"]),
        int(cfg["displacement_window"]),
        int(cfg["efficiency_window"]),
        int(cfg["choppiness_period"]),
        int(cfg["atr_period"]),
    )
    # The first row cannot have a return/ADX history at all.  A single trailing
    # NaN is a data hole, not warm-up, and is left visible for the DQ report.
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return IndicatorSet(frame=frame, feature_columns=feature_columns, warmup_bars=warmup)
