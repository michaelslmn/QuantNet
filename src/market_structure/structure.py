"""Causal market-structure extraction.

All structure at bar t uses only bars <= t. Swings are confirmed only after
`swing_right_bars` have elapsed, so the live view never uses unconfirmed pivots.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd


@dataclass
class SwingPoint:
    index: int
    timestamp: pd.Timestamp
    price: float
    kind: str  # high/low
    confirmed_index: int


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df['high'].astype(float)
    low = df['low'].astype(float)
    close = df['close'].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat([(high-low).abs(), (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def detect_confirmed_swings(df: pd.DataFrame, left: int = 2, right: int = 2, min_swing_atr: float = 0.25, atr_period: int = 14) -> pd.DataFrame:
    """Return swing rows confirmed by right bars. Causal: confirmed_index = i+right."""
    high = df['high'].astype(float).to_numpy()
    low = df['low'].astype(float).to_numpy()
    atr = _atr(df, atr_period).to_numpy(dtype=float)
    idx = df.index
    rows: List[Dict[str, Any]] = []
    n = len(df)
    for i in range(left, n-right):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        w_h = high[i-left:i+right+1]
        w_l = low[i-left:i+right+1]
        h = high[i]
        l = low[i]
        if h == np.max(w_h) and np.count_nonzero(w_h == h) == 1:
            local_min = np.min(w_l)
            if (h - local_min) >= min_swing_atr * a:
                rows.append({'index': i, 'timestamp': idx[i], 'price': float(h), 'kind': 'high', 'confirmed_index': i+right, 'confirmed_timestamp': idx[i+right]})
        if l == np.min(w_l) and np.count_nonzero(w_l == l) == 1:
            local_max = np.max(w_h)
            if (local_max - l) >= min_swing_atr * a:
                rows.append({'index': i, 'timestamp': idx[i], 'price': float(l), 'kind': 'low', 'confirmed_index': i+right, 'confirmed_timestamp': idx[i+right]})
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=['index','timestamp','price','kind','confirmed_index','confirmed_timestamp'])
    return out.sort_values(['confirmed_index','index']).reset_index(drop=True)


def structure_state(df: pd.DataFrame, swings: pd.DataFrame, *, atr_period: int = 14, bos_atr_buffer: float = 0.10) -> pd.DataFrame:
    """Per-bar structure labels using only swings confirmed <= bar index."""
    close = df['close'].astype(float).to_numpy()
    atr = _atr(df, atr_period).to_numpy(dtype=float)
    n = len(df)
    last_high_arr = np.full(n, np.nan)
    last_low_arr = np.full(n, np.nan)
    prev_high_arr = np.full(n, np.nan)
    prev_low_arr = np.full(n, np.nan)
    state_arr = np.empty(n, dtype=object)
    bos_arr = np.empty(n, dtype=object)
    mss_arr = np.empty(n, dtype=object)
    last_bos_arr = np.empty(n, dtype=object)
    last_mss_arr = np.empty(n, dtype=object)
    dist_high = np.full(n, np.nan)
    dist_low = np.full(n, np.nan)

    last_high = None
    last_low = None
    prev_high = None
    prev_low = None
    trend = 'range'
    last_bos = None
    last_mss = None
    swing_by_confirm: Dict[int, List[Dict[str, Any]]] = {}
    if not swings.empty:
        for row in swings[['kind','price','confirmed_index']].to_dict('records'):
            swing_by_confirm.setdefault(int(row['confirmed_index']), []).append(row)

    for i in range(n):
        for s in swing_by_confirm.get(i, []):
            if s['kind'] == 'high':
                prev_high = last_high
                last_high = float(s['price'])
            else:
                prev_low = last_low
                last_low = float(s['price'])
        c = float(close[i])
        a = float(atr[i]) if np.isfinite(atr[i]) else np.nan
        buf = bos_atr_buffer * a if np.isfinite(a) else 0.0
        bos = None
        mss = None
        if last_high is not None and c > last_high + buf:
            bos = 'bullish_bos'
        if last_low is not None and c < last_low - buf:
            bos = 'bearish_bos'
        if bos == 'bullish_bos' and trend == 'downtrend':
            mss = 'bullish_mss'; trend = 'uptrend'
        elif bos == 'bearish_bos' and trend == 'uptrend':
            mss = 'bearish_mss'; trend = 'downtrend'
        elif bos == 'bullish_bos':
            trend = 'uptrend'
        elif bos == 'bearish_bos':
            trend = 'downtrend'
        else:
            if last_high is not None and prev_high is not None and last_low is not None and prev_low is not None:
                if last_high <= prev_high + buf and last_low >= prev_low - buf:
                    trend = 'range'
        if bos:
            last_bos = bos
        if mss:
            last_mss = mss

        last_high_arr[i] = np.nan if last_high is None else last_high
        last_low_arr[i] = np.nan if last_low is None else last_low
        prev_high_arr[i] = np.nan if prev_high is None else prev_high
        prev_low_arr[i] = np.nan if prev_low is None else prev_low
        state_arr[i] = trend
        bos_arr[i] = bos
        mss_arr[i] = mss
        last_bos_arr[i] = last_bos
        last_mss_arr[i] = last_mss
        if last_high is not None and np.isfinite(a) and a > 0:
            dist_high[i] = (last_high - c) / a
        if last_low is not None and np.isfinite(a) and a > 0:
            dist_low[i] = (c - last_low) / a

    out = pd.DataFrame({
        'close': close,
        'atr': atr,
        'last_swing_high': last_high_arr,
        'last_swing_low': last_low_arr,
        'prev_swing_high': prev_high_arr,
        'prev_swing_low': prev_low_arr,
        'structure_state': state_arr,
        'bos': bos_arr,
        'mss': mss_arr,
        'last_bos': last_bos_arr,
        'last_mss': last_mss_arr,
        'distance_to_last_high_atr': dist_high,
        'distance_to_last_low_atr': dist_low,
    }, index=df.index)
    return out


def support_resistance_levels(swings: pd.DataFrame, asof_index: int, *, lookback_swings: int = 20, tolerance: float = 0.003) -> Dict[str, Any]:
    """Build simple SR levels from confirmed swings only (confirmed_index <= asof_index)."""
    avail = swings[swings['confirmed_index'] <= int(asof_index)].tail(lookback_swings)
    levels: List[Dict[str, Any]] = []
    for _, s in avail.iterrows():
        p = float(s['price'])
        matched = None
        for lvl in levels:
            if abs(p - lvl['price']) / max(abs(lvl['price']), 1e-9) <= tolerance:
                lvl['touches'] += 1
                lvl['price'] = (lvl['price'] * (lvl['touches']-1) + p) / lvl['touches']
                lvl['kind'] = 'both' if lvl['kind'] != s['kind'] else lvl['kind']
                matched = lvl
                break
        if matched is None:
            levels.append({'price': p, 'touches': 1, 'kind': str(s['kind']), 'last_index': int(s['index'])})
    levels = sorted(levels, key=lambda x: (x['touches'], x['last_index']), reverse=True)
    return {'levels': levels, 'n_levels': len(levels)}
