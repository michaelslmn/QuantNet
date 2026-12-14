"""Causal reversal indicators and market-structure events.

Every routine in this module uses only bars up to and including the bar being
evaluated.  A swing pivot at bar ``p`` needs ``right`` subsequent bars to be
confirmed; its confirmation is therefore stamped at ``p + right`` and the value
at row ``t`` never reads a bar after ``t``.  This is the key property that keeps
walk-forward labels free of look-ahead.

Where a primitive already exists in :mod:`src.features` (ATR, RSI, MACD, ADX,
EMA) it is reused rather than copied.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from ..features import adx, atr, ema, macd, rsi


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    den = pd.to_numeric(denominator, errors="coerce").astype(float)
    num = pd.to_numeric(numerator, errors="coerce").astype(float)
    out = num / den.replace(0.0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


def stochastic_rsi(
    close: pd.Series,
    rsi_period: int = 14,
    stoch_period: int = 14,
    smooth_k: int = 3,
) -> Tuple[pd.Series, pd.Series]:
    """Stochastic RSI %K/%D.  All windows end at the current bar."""
    value = rsi(close, rsi_period)
    low = value.rolling(stoch_period, min_periods=stoch_period).min()
    high = value.rolling(stoch_period, min_periods=stoch_period).max()
    raw_k = _safe_ratio(value - low, high - low) * 100.0
    k = raw_k.rolling(smooth_k, min_periods=1).mean()
    d = k.rolling(smooth_k, min_periods=1).mean()
    return k, d


def money_flow_index(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Money Flow Index over ``period`` bars, causal."""
    typical = (high + low + close) / 3.0
    flow = typical * volume
    direction = typical.diff()
    positive = flow.where(direction > 0, 0.0)
    negative = flow.where(direction < 0, 0.0)
    pos_sum = positive.rolling(period, min_periods=period).sum()
    neg_sum = negative.rolling(period, min_periods=period).sum()
    ratio = _safe_ratio(pos_sum, neg_sum)
    return 100.0 - (100.0 / (1.0 + ratio))


def bollinger_bands(
    close: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Return upper, lower, bandwidth and %B (all causal)."""
    middle = close.rolling(window, min_periods=window).mean()
    sigma = close.rolling(window, min_periods=window).std(ddof=0)
    upper = middle + num_std * sigma
    lower = middle - num_std * sigma
    width = _safe_ratio(upper - lower, middle)
    percent_b = _safe_ratio(close - lower, upper - lower)
    return upper, lower, width, percent_b


def on_balance_volume(close: pd.Series, volume: pd.Series) -> pd.Series:
    sign = np.sign(close.diff().fillna(0.0))
    return (sign * volume).cumsum()


def volume_pressure(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    volume: pd.Series,
    window: int = 24,
) -> Tuple[pd.Series, pd.Series]:
    """Volume spike ratio and a close-location-value buy/sell pressure.

    The second series is bounded in ``[-1, 1]``: positive means buyers closed
    in the upper part of the bar on above-average volume.
    """
    avg = volume.rolling(window, min_periods=window).mean()
    spike = _safe_ratio(volume, avg)
    clv = _safe_ratio((2.0 * close - high - low), (high - low)).fillna(0.0)
    pressure = clv * spike
    return spike, pressure


def confirmed_swings(
    high: pd.Series,
    low: pd.Series,
    atr_series: pd.Series,
    left: int = 3,
    right: int = 3,
    min_swing_atr: float = 0.4,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Causally confirmed swing pivots.

    Returns ``(swing_high, swing_low, high_level, low_level)``.  A True at row
    ``t`` means a pivot at ``t - right`` has just been confirmed using data up
    to ``t``; the corresponding level is the pivot's actual high/low price.
    """
    h = high.astype(float).to_numpy()
    lo = low.astype(float).to_numpy()
    a = atr_series.astype(float).to_numpy()
    n = len(h)
    flag_h = np.zeros(n, dtype=bool)
    flag_l = np.zeros(n, dtype=bool)
    level_h = np.full(n, np.nan)
    level_l = np.full(n, np.nan)

    for t in range(left + right, n):
        p = t - right
        if p <= 0 or not np.isfinite(a[t]):
            continue
        left_h = np.nanmax(h[p - left : p]) if left else -np.inf
        right_h = np.nanmax(h[p + 1 : p + right + 1]) if right else -np.inf
        left_l = np.nanmin(lo[p - left : p]) if left else np.inf
        right_l = np.nanmin(lo[p + 1 : p + right + 1]) if right else np.inf
        if h[p] >= max(left_h, right_h) and (h[p] - min(left_l, lo[p])) >= min_swing_atr * a[t]:
            flag_h[t] = True
            level_h[t] = h[p]
        if lo[p] <= min(left_l, right_l) and (max(left_h, h[p]) - lo[p]) >= min_swing_atr * a[t]:
            flag_l[t] = True
            level_l[t] = lo[p]

    index = high.index
    return (
        pd.Series(flag_h, index=index),
        pd.Series(flag_l, index=index),
        pd.Series(level_h, index=index),
        pd.Series(level_l, index=index),
    )


def structure_events(
    close: pd.Series,
    atr_series: pd.Series,
    swing_high: pd.Series,
    swing_low: pd.Series,
    high_level: pd.Series,
    low_level: pd.Series,
    *,
    noise_atr: float = 1.2,
    min_displacement_atr: float = 0.0,
    direction: np.ndarray | None = None,
) -> pd.DataFrame:
    """Break of structure (BOS) and change of character (CHoCH), causally.

    A level is consumed once broken, so a single swing cannot generate repeated
    events.  ``direction`` is +1/-1/0 (bull/bear/sideways) at each bar; when it
    is supplied, a break against it is classified as CHoCH.  Otherwise an
    internal EMA direction is used only for that classification.
    """
    c = close.astype(float).to_numpy()
    a = atr_series.astype(float).to_numpy()
    sh = swing_high.to_numpy(dtype=bool)
    sl = swing_low.to_numpy(dtype=bool)
    lvl_h = high_level.astype(float).to_numpy()
    lvl_l = low_level.astype(float).to_numpy()
    n = len(c)

    if direction is None:
        fast = ema(close, 20).to_numpy()
        slow = ema(close, 50).to_numpy()
        direction = np.where(np.isfinite(fast) & np.isfinite(slow), np.sign(fast - slow), 0)

    bos_up = np.zeros(n, dtype=bool)
    bos_down = np.zeros(n, dtype=bool)
    choch_up = np.zeros(n, dtype=bool)
    choch_down = np.zeros(n, dtype=bool)
    last_sh = np.full(n, np.nan)
    last_sl = np.full(n, np.nan)

    known_h = np.nan
    known_l = np.nan
    for t in range(n):
        if sh[t] and np.isfinite(lvl_h[t]):
            known_h = lvl_h[t]
        if sl[t] and np.isfinite(lvl_l[t]):
            known_l = lvl_l[t]
        if not np.isfinite(a[t]):
            last_sh[t], last_sl[t] = known_h, known_l
            continue
        move = abs(c[t] - c[t - 1]) if t else 0.0
        displaced = move >= min_displacement_atr * a[t]
        if displaced and np.isfinite(known_h) and c[t] > known_h + noise_atr * a[t]:
            bos_up[t] = True
            if direction[t] < 0:
                choch_up[t] = True
            known_h = np.nan
        elif displaced and np.isfinite(known_l) and c[t] < known_l - noise_atr * a[t]:
            bos_down[t] = True
            if direction[t] > 0:
                choch_down[t] = True
            known_l = np.nan
        last_sh[t], last_sl[t] = known_h, known_l

    index = close.index
    return pd.DataFrame(
        {
            "bos_up": bos_up,
            "bos_down": bos_down,
            "choch_up": choch_up,
            "choch_down": choch_down,
            "last_swing_high": last_sh,
            "last_swing_low": last_sl,
        },
        index=index,
    )


def divergence_at_swings(
    close: pd.Series,
    oscillator: pd.Series,
    swing_high: pd.Series,
    swing_low: pd.Series,
    *,
    lookback: int = 48,
) -> Tuple[pd.Series, pd.Series]:
    """Bearish/bullish divergence confirmed at swing pivots.

    Bearish divergence: a higher price high with a lower oscillator high.
    Bullish divergence: a lower price low with a higher oscillator low.  The
    returned booleans are True only on confirmation bars; use ``.rolling`` to
    turn them into a "recently observed" feature.
    """
    c = close.astype(float).to_numpy()
    o = oscillator.astype(float).to_numpy()
    sh = swing_high.to_numpy(dtype=bool)
    sl = swing_low.to_numpy(dtype=bool)
    n = len(c)
    bear = np.zeros(n, dtype=bool)
    bull = np.zeros(n, dtype=bool)
    prev_h_price = prev_h_osc = prev_l_price = prev_l_osc = np.nan
    for t in range(n):
        if sh[t] and np.isfinite(o[t]):
            if np.isfinite(prev_h_price) and c[t] > prev_h_price and o[t] < prev_h_osc:
                bear[t] = True
            prev_h_price, prev_h_osc = c[t], o[t]
        if sl[t] and np.isfinite(o[t]):
            if np.isfinite(prev_l_price) and c[t] < prev_l_price and o[t] > prev_l_osc:
                bull[t] = True
            prev_l_price, prev_l_osc = c[t], o[t]
    index = close.index
    return (
        pd.Series(bear, index=index),
        pd.Series(bull, index=index),
    )


def trend_direction(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    atr_series: pd.Series,
    *,
    ema_fast: int = 20,
    ema_slow: int = 50,
    adx_period: int = 14,
    adx_threshold: float = 20.0,
    sideways_atr_band: float = 0.6,
) -> pd.Series:
    """Causal +1/-1/0 trend state from EMA separation and ADX.

    This is a *fallback* used when the existing Trend Intelligence state is
    unavailable; callers should prefer the subsystem's causal classification.
    """
    fast = ema(close, ema_fast)
    slow = ema(close, ema_slow)
    adx_line, _, _ = adx(high, low, close, adx_period)
    separation = _safe_ratio(fast - slow, atr_series) * 100.0
    strong = adx_line >= adx_threshold
    up = (separation >= sideways_atr_band * 100.0) & strong
    down = (separation <= -sideways_atr_band * 100.0) & strong
    out = pd.Series(0, index=close.index, dtype="int8")
    out[up] = 1
    out[down] = -1
    return out
