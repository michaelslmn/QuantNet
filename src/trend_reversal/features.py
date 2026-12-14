"""Feature assembly for reversal probabilities.

All inputs are causal.  Existing primitives from :mod:`src.features` are reused
for ATR, RSI, MACD, ADX, EMA and rolling volatility; only reversal-specific
measures (divergence, structure, volume pressure, Bollinger, stochastic RSI,
MFI) are added here.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..features import adx, atr, ema, log_return, macd, rsi, rolling_std, rolling_zscore
from .config import TREND_CLASSES, TrendReversalSettings
from .indicators import (
    bollinger_bands,
    confirmed_swings,
    divergence_at_swings,
    money_flow_index,
    on_balance_volume,
    stochastic_rsi,
    structure_events,
    trend_direction,
    volume_pressure,
)

_TREND_CODE = {"Bullish": 1, "Bearish": -1, "Sideways": 0}


def _bars_since(flags: pd.Series) -> pd.Series:
    values = flags.to_numpy(dtype=bool)
    out = np.full(len(values), np.nan)
    last = -1.0
    for i, flag in enumerate(values):
        if flag:
            last = float(i)
        out[i] = i - last if last >= 0 else np.nan
    return pd.Series(out, index=flags.index)


def _recent(flags: pd.Series, window: int) -> pd.Series:
    return flags.astype(float).rolling(window, min_periods=1).max()


def base_feature_columns(frame: pd.DataFrame) -> List[str]:
    return [c for c in frame.columns if not c.startswith("regime_")]


def regime_feature_columns(frame: pd.DataFrame) -> List[str]:
    return [c for c in frame.columns if c.startswith("regime_")]


def feature_documentation() -> pd.DataFrame:
    rows = [
        ("momentum", "rsi", "RSI(14); divergence input"),
        ("momentum", "roc_4/12/24", "Short/medium rate of change"),
        ("momentum", "macd_hist", "MACD histogram; sign change is deterioration"),
        ("momentum", "macd_hist_slope", "MACD histogram slope over 4 bars"),
        ("momentum", "stoch_k/stoch_d", "Stochastic RSI; divergence input"),
        ("trend", "adx/adx_slope", "Trend strength and its weakening"),
        ("trend", "di_spread", "+DI minus -DI"),
        ("trend", "ema20_dev/ema50_dev/ema200_dev", "(Close - EMA) / ATR"),
        ("trend", "ema20_50_prox/ema50_200_prox", "EMA separation / ATR; crossover proximity"),
        ("trend", "trend_dir", "-1/0/+1 causal trend state"),
        ("volatility", "atr_pct/atr_change", "ATR / close and ATR regime change"),
        ("volatility", "bb_width/bb_pct_b", "Bollinger bandwidth and position"),
        ("volatility", "vol_z_*", "Realised-volatility z-score by horizon window"),
        ("volume", "mfi", "Money Flow Index; divergence input"),
        ("volume", "obv_slope", "Causal OBV slope"),
        ("volume", "volume_spike/buy_sell_pressure", "Volume shock and signed pressure"),
        ("structure", "bos_*/choch_*", "Recently confirmed breaks / character changes"),
        ("structure", "dist_to_swing_*_atr", "Distance to last confirmed swing / ATR"),
        ("divergence", "*_div_*", "Divergence observed at confirmed swing pivots"),
    ]
    return pd.DataFrame(rows, columns=["group", "column", "meaning"])


def build_feature_matrix(
    ohlcv: pd.DataFrame,
    settings: TrendReversalSettings,
    *,
    trend_state: Optional[pd.Series] = None,
    regime_features: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build the causal reversal feature frame aligned to ``ohlcv.index``."""
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(ohlcv.columns)
    if missing:
        raise ValueError(f"ohlcv is missing columns: {sorted(missing)}")
    close = ohlcv["close"].astype(float)
    high = ohlcv["high"].astype(float)
    low = ohlcv["low"].astype(float)
    volume = ohlcv["volume"].astype(float)
    index = ohlcv.index
    f = settings.features
    labels = settings.labels

    out: Dict[str, pd.Series] = {}
    atr_series = atr(high, low, close, int(f["atr_period"]))
    out["atr_pct"] = atr_series / close.replace(0.0, np.nan)
    out["atr_change"] = _safe(atr_series / atr_series.shift(24) - 1.0)

    rsi_series = rsi(close, int(f["rsi_period"]))
    out["rsi"] = rsi_series
    for window in (4, 12, 24):
        out[f"roc_{window}"] = _safe(close / close.shift(window) - 1.0)

    macd_line, macd_signal_line, macd_hist = macd(
        close, int(f["macd_fast"]), int(f["macd_slow"]), int(f["macd_signal"])
    )
    out["macd_hist"] = _safe(macd_hist / atr_series)
    out["macd_hist_slope"] = _safe(out["macd_hist"].diff(4))

    stoch_k, stoch_d = stochastic_rsi(
        close, int(f["rsi_period"]), int(f["stoch_period"]), int(f["stoch_smooth"])
    )
    out["stoch_k"] = stoch_k
    out["stoch_d"] = stoch_d
    out["stoch_deterioration"] = _safe(stoch_k.diff(4))

    adx_line, plus_di, minus_di = adx(high, low, close, int(f["adx_period"]))
    out["adx"] = adx_line
    out["adx_slope"] = _safe(adx_line.diff(4))
    out["di_spread"] = _safe(plus_di - minus_di)

    ema_fast = ema(close, int(f["ema_fast"]))
    ema_slow = ema(close, int(f["ema_slow"]))
    ema_long = ema(close, int(f["ema_long"]))
    for name, line in (("ema20", ema_fast), ("ema50", ema_slow), ("ema200", ema_long)):
        out[f"{name}_dev"] = _safe((close - line) / atr_series)
    out["ema20_50_prox"] = _safe((ema_fast - ema_slow).abs() / atr_series)
    out["ema50_200_prox"] = _safe((ema_slow - ema_long).abs() / atr_series)

    mfi = money_flow_index(high, low, close, volume, int(f["mfi_period"]))
    out["mfi"] = mfi
    obv = on_balance_volume(close, volume)
    out["obv_slope"] = _safe(obv.diff(12) / volume.rolling(24, min_periods=1).mean())
    spike, pressure = volume_pressure(close, high, low, volume, int(f["volume_window"]))
    out["volume_spike"] = spike
    out["buy_sell_pressure"] = pressure

    _, _, bb_width, bb_pct_b = bollinger_bands(
        close, int(f["bb_window"]), float(f["bb_std"])
    )
    out["bb_width"] = bb_width
    out["bb_pct_b"] = bb_pct_b

    returns = log_return(close)
    for window in [int(w) for w in f["vol_windows"]]:
        vol = rolling_std(returns, window)
        out[f"vol_{window}"] = vol
        out[f"vol_z_{window}"] = rolling_zscore(vol, max(window * 4, 96))
        out[f"vol_chg_{window}"] = _safe(vol / vol.shift(window) - 1.0)
    out["vol_shock"] = _safe(out[f"vol_4"] / out[f"vol_96"]) if 4 in f["vol_windows"] and 96 in f["vol_windows"] else np.nan

    if trend_state is None:
        direction = trend_direction(
            high,
            low,
            close,
            atr_series,
            ema_fast=int(f["ema_fast"]),
            ema_slow=int(f["ema_slow"]),
            adx_period=int(f["adx_period"]),
            adx_threshold=float(settings.trend["adx_threshold"]),
            sideways_atr_band=float(settings.trend["sideways_atr_band"]),
        )
    else:
        direction = pd.Series(
            [_TREND_CODE.get(str(v), 0) for v in trend_state], index=index, dtype="int8"
        )
    out["trend_dir"] = direction.astype(float)

    swing_h, swing_l, level_h, level_l = confirmed_swings(
        high,
        low,
        atr_series,
        int(labels["swing_left"]),
        int(labels["swing_right"]),
        float(labels["min_swing_atr"]),
    )
    structure = structure_events(
        close,
        atr_series,
        swing_h,
        swing_l,
        level_h,
        level_l,
        noise_atr=float(labels["noise_atr"]),
        min_displacement_atr=float(labels["displacement_atr"]),
        direction=direction.to_numpy(),
    )
    cluster = int(labels["cluster_bars"])
    for column in ("bos_up", "bos_down", "choch_up", "choch_down"):
        out[column] = _recent(structure[column], cluster)
    out["dist_to_swing_high_atr"] = _safe((close - structure["last_swing_high"]) / atr_series)
    out["dist_to_swing_low_atr"] = _safe((close - structure["last_swing_low"]) / atr_series)
    out["swing_high_age"] = _bars_since(swing_h)
    out["swing_low_age"] = _bars_since(swing_l)

    lookback = int(f["divergence_lookback"])
    oscillators = {
        "rsi": rsi_series,
        "macd": macd_hist,
        "roc": out["roc_12"],
        "stoch": stoch_k,
        "mfi": mfi,
    }
    for name, series in oscillators.items():
        bear, bull = divergence_at_swings(
            close, series, swing_h, swing_l, lookback=lookback
        )
        out[f"div_{name}_bear"] = _recent(bear, lookback)
        out[f"div_{name}_bull"] = _recent(bull, lookback)

    frame = pd.DataFrame(out, index=index)
    if regime_features is not None:
        extra = regime_features.reindex(index).copy()
        extra = extra.loc[:, [c for c in extra.columns if str(c).startswith("regime_")]]
        frame = pd.concat([frame, extra], axis=1)
    return frame.replace([np.inf, -np.inf], np.nan)


def _safe(series: pd.Series) -> pd.Series:
    return series.replace([np.inf, -np.inf], np.nan)


def ready_mask(frame: pd.DataFrame, settings: TrendReversalSettings) -> np.ndarray:
    """Rows with enough history for the slowest configured feature."""
    warmup = (
        max(
            int(settings.features["ema_long"]),
            int(settings.features["divergence_lookback"]),
            int(settings.features["vol_windows"][-1]) * 4,
        )
        + int(settings.labels["swing_left"])
        + int(settings.labels["swing_right"])
    )
    finite = frame.notna().sum(axis=1)
    expected = frame.shape[1] * 0.5
    return (np.arange(len(frame)) >= warmup) & (finite >= expected).to_numpy()


def feature_snapshot(row: pd.Series) -> Dict[str, float]:
    """JSON-ready feature snapshot for an immutable ledger row."""
    out: Dict[str, float] = {}
    for key, value in row.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            out[str(key)] = round(number, 6)
    return out


def feature_groups(frame: pd.DataFrame) -> Mapping[str, Sequence[str]]:
    groups: Dict[str, List[str]] = {}
    for column in frame.columns:
        if column.startswith("regime_"):
            name = "regime"
        elif column.startswith("div_"):
            name = "divergence"
        elif column.startswith("bos_") or column.startswith("choch_") or "swing" in column:
            name = "structure"
        elif column.startswith("vol") or column.startswith("bb_") or column.startswith("atr_"):
            name = "volatility"
        elif column.startswith("obv") or column.startswith("volume") or column in {"mfi", "buy_sell_pressure"}:
            name = "volume"
        elif column.startswith("ema") or column.startswith("adx") or column in {"trend_dir", "di_spread"}:
            name = "trend"
        else:
            name = "momentum"
        groups.setdefault(name, []).append(column)
    return groups


__all__ = [
    "base_feature_columns",
    "build_feature_matrix",
    "feature_documentation",
    "feature_groups",
    "feature_snapshot",
    "ready_mask",
    "regime_feature_columns",
]
