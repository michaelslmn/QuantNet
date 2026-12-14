"""Causal features and future high/low targets for expected price ranges.

Every feature in :func:`build_feature_bundle` is a function of bars at or before
its own timestamp.  The only forward-looking code is :func:`build_range_targets`,
which is never returned to a model as an input.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from ..features import adx, atr, true_range
from .config import ExpectedRangeSettings


class ExpectedRangeDataError(ValueError):
    """Invalid OHLCV data for a range forecast."""


@dataclass
class FeatureBundle:
    frame: pd.DataFrame
    columns: List[str]
    market_regime: pd.Series
    vol_regime: pd.Series
    atr_pct: pd.Series
    rv_per_bar: pd.Series

    def select(self, origin: int, columns: Sequence[str] | None = None) -> pd.Series:
        chosen = list(columns or self.columns)
        row = self.frame.iloc[int(origin)]
        return row.loc[chosen].astype("float64")


@dataclass
class RangeTarget:
    horizon_bars: int
    upper_log: np.ndarray
    median_log: np.ndarray
    lower_log: np.ndarray
    upper_price: np.ndarray
    lower_price: np.ndarray
    end_price: np.ndarray
    end_index: np.ndarray
    mature: np.ndarray


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    out = numerator / denominator.where(denominator != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def _validate_ohlcv(ohlcv: pd.DataFrame) -> None:
    if ohlcv is None or ohlcv.empty:
        raise ExpectedRangeDataError("OHLCV frame is empty")
    required = ("open", "high", "low", "close", "volume")
    missing = [column for column in required if column not in ohlcv.columns]
    if missing:
        raise ExpectedRangeDataError(f"OHLCV frame is missing columns: {missing}")
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise ExpectedRangeDataError("OHLCV index must be a DatetimeIndex")
    values = ohlcv[list(required)].apply(pd.to_numeric, errors="coerce")
    if values[["high", "low", "close"]].isna().any().any():
        raise ExpectedRangeDataError("OHLCV high/low/close contains invalid values")
    if (values[["high", "low", "close"]] <= 0).any().any():
        raise ExpectedRangeDataError("OHLCV high/low/close must be strictly positive")
    bad_high_low = values["high"] < values["low"]
    if bad_high_low.any():
        raise ExpectedRangeDataError(
            f"OHLCV has {int(bad_high_low.sum())} row(s) where high < low"
        )


def build_feature_bundle(
    ohlcv: pd.DataFrame, settings: ExpectedRangeSettings
) -> FeatureBundle:
    """Build a strictly causal feature matrix from OHLCV."""
    _validate_ohlcv(ohlcv)
    cfg = settings.features
    close = ohlcv["close"].astype("float64")
    high = ohlcv["high"].astype("float64")
    low = ohlcv["low"].astype("float64")
    volume = ohlcv["volume"].astype("float64").clip(lower=0.0)
    log_close = np.log(close)
    ret_1 = log_close.diff()

    frame = pd.DataFrame(index=ohlcv.index)
    for window in (1, 4, 12, 24, 48, 96):
        frame[f"ret_{window}"] = log_close.diff(window)
    frame["ret_accel_4"] = frame["ret_4"] - frame["ret_4"].shift(4)
    frame["ret_accel_12"] = frame["ret_12"] - frame["ret_12"].shift(12)

    for window in cfg["vol_windows"]:
        frame[f"rv_{window}"] = ret_1.rolling(window, min_periods=window).std(ddof=0)
        frame[f"rv_sq_{window}"] = (
            ret_1.pow(2).rolling(window, min_periods=window).mean()
        )
    base_window = 24 if 24 in cfg["vol_windows"] else max(cfg["vol_windows"])
    rv_base = frame[f"rv_{base_window}"]

    for window in cfg["range_windows"]:
        range_pct = _safe_div(high - low, close)
        frame[f"range_pct_{window}"] = range_pct.rolling(
            window, min_periods=min(window, 12)
        ).mean()
        frame[f"range_max_pct_{window}"] = _safe_div(
            high.rolling(window, min_periods=min(window, 12)).max() - close, close
        )
        frame[f"range_min_pct_{window}"] = _safe_div(
            low.rolling(window, min_periods=min(window, 12)).min() - close, close
        )

    atr_ = atr(high, low, close, int(cfg["atr_period"]))
    atr_pct = _safe_div(atr_, close)
    frame["atr_pct"] = atr_pct
    frame["atr_change"] = atr_pct - atr_pct.shift(4)
    frame["tr_pct"] = _safe_div(true_range(high, low, close), close)

    ema_fast = close.ewm(span=int(cfg["ema_fast"]), adjust=False).mean()
    ema_slow = close.ewm(span=int(cfg["ema_slow"]), adjust=False).mean()
    frame["ema_spread"] = _safe_div(ema_fast - ema_slow, ema_slow)
    frame["price_vs_fast"] = _safe_div(close - ema_fast, ema_fast)
    frame["price_vs_slow"] = _safe_div(close - ema_slow, ema_slow)

    adx_value, plus_di, minus_di = adx(high, low, close, int(cfg["adx_period"]))
    frame["adx"] = adx_value
    frame["di_spread"] = plus_di - minus_di
    frame["plus_di"] = plus_di
    frame["minus_di"] = minus_di

    threshold = float(cfg["regime_adx_threshold"])
    bull = (ema_fast > ema_slow) & (adx_value >= threshold)
    bear = (ema_fast < ema_slow) & (adx_value >= threshold)
    market_regime = pd.Series("SIDEWAYS", index=ohlcv.index, dtype="object")
    market_regime.loc[bull] = "BULL"
    market_regime.loc[bear] = "BEAR"
    market_regime.loc[adx_value.isna()] = pd.NA
    frame["market_bull"] = (market_regime == "BULL").astype("float64").where(adx_value.notna())
    frame["market_bear"] = (market_regime == "BEAR").astype("float64").where(adx_value.notna())

    percentile_window = int(cfg["vol_percentile_window"])
    vol_percentile = rv_base.rolling(
        percentile_window, min_periods=max(24, percentile_window // 2)
    ).rank(pct=True)
    frame["vol_percentile"] = vol_percentile
    frame["vol_of_vol"] = rv_base.rolling(percentile_window, min_periods=24).std(ddof=0)
    vol_regime = pd.Series("MID", index=ohlcv.index, dtype="object")
    vol_regime.loc[vol_percentile < 0.33] = "LOW"
    vol_regime.loc[vol_percentile >= 0.66] = "HIGH"
    vol_regime.loc[vol_percentile.isna()] = pd.NA
    frame["vol_high"] = (vol_regime == "HIGH").astype("float64").where(vol_percentile.notna())
    frame["vol_low"] = (vol_regime == "LOW").astype("float64").where(vol_percentile.notna())

    frame["volume_change"] = _safe_div(volume.diff(), volume.shift(1))
    volume_mean = volume.rolling(int(cfg["volume_window"]), min_periods=int(cfg["volume_window"])).mean()
    frame["volume_ma_ratio"] = _safe_div(volume, volume_mean)

    hour = frame.index.hour + frame.index.minute / 60.0
    frame["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    frame["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    frame = frame.replace([np.inf, -np.inf], np.nan)
    columns = [column for column in frame.columns if frame[column].notna().any()]
    return FeatureBundle(
        frame=frame,
        columns=columns,
        market_regime=market_regime,
        vol_regime=vol_regime,
        atr_pct=atr_pct,
        rv_per_bar=rv_base,
    )


def build_range_targets(
    ohlcv: pd.DataFrame, horizon_bars: int
) -> RangeTarget:
    """Future high/low extremes over the next ``horizon_bars`` closed candles.

    For origin ``t`` the target window is ``[t+1, t+h]`` inclusive.  A target is
    mature only when ``t+h`` is inside the supplied frame.
    """
    _validate_ohlcv(ohlcv)
    horizon = int(horizon_bars)
    if horizon < 1:
        raise ExpectedRangeDataError("horizon_bars must be >= 1")
    close = ohlcv["close"].astype("float64").to_numpy()
    high = ohlcv["high"].astype("float64").to_numpy()
    low = ohlcv["low"].astype("float64").to_numpy()
    n = len(close)
    upper_price = np.full(n, np.nan, dtype="float64")
    lower_price = np.full(n, np.nan, dtype="float64")
    end_price = np.full(n, np.nan, dtype="float64")
    end_index = np.full(n, -1, dtype="int64")
    mature = np.zeros(n, dtype=bool)

    if n > horizon:
        # sliding_window_view(values, h)[k] == values[k:k+h].  We need k=t+1.
        high_windows = np.lib.stride_tricks.sliding_window_view(high, horizon)[1:]
        low_windows = np.lib.stride_tricks.sliding_window_view(low, horizon)[1:]
        count = high_windows.shape[0]
        upper_price[:count] = high_windows.max(axis=1)
        lower_price[:count] = low_windows.min(axis=1)
        end_index[:count] = np.arange(1, count + 1, dtype="int64") + horizon - 1
        end_price[:count] = close[end_index[:count]]
        mature[:count] = True

    with np.errstate(divide="ignore", invalid="ignore"):
        upper_log = np.log(upper_price / close)
        lower_log = np.log(lower_price / close)
        median_log = np.log(end_price / close)
    return RangeTarget(
        horizon_bars=horizon,
        upper_log=upper_log,
        median_log=median_log,
        lower_log=lower_log,
        upper_price=upper_price,
        lower_price=lower_price,
        end_price=end_price,
        end_index=end_index,
        mature=mature,
    )
