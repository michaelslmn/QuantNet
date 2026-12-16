"""Causal feature matrix for market-structure intelligence.

Only trailing windows / past-confirmed structure are used. No future bars,
no centered windows, no future-fitted scalers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from .structure import _atr, detect_confirmed_swings, structure_state


@dataclass
class FeatureBundle:
    features: pd.DataFrame
    structure: pd.DataFrame
    swings: pd.DataFrame


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    avg_up = up.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    avg_down = down.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rs = avg_up / avg_down.replace(0.0, np.nan)
    return 100 - (100 / (1 + rs))


def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df['high'].astype(float)
    low = df['low'].astype(float)
    close = df['close'].astype(float)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr1 = (high - low)
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1/period, adjust=False, min_periods=period).mean() / atr.replace(0,np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1/period, adjust=False, min_periods=period).mean() / atr.replace(0,np.nan)
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0,np.nan)) * 100
    return dx.ewm(alpha=1/period, adjust=False, min_periods=period).mean()


def build_feature_bundle(df: pd.DataFrame, cfg: Dict[str, any] | None = None, feature_set: str = 'full') -> FeatureBundle:
    cfg = cfg or {}
    left = int(cfg.get('swing_left_bars', 2))
    right = int(cfg.get('swing_right_bars', 2))
    min_swing_atr = float(cfg.get('min_swing_atr', 0.25))
    atr_period = int(cfg.get('atr_period', 14))
    ema_fast = int(cfg.get('ema_fast', 20))
    ema_slow = int(cfg.get('ema_slow', 50))
    rsi_period = int(cfg.get('rsi_period', 14))
    adx_period = int(cfg.get('adx_period', 14))
    vol_windows = list(cfg.get('vol_windows', [4,12,24,48,96]))

    # cache by data identity + structure config + feature set (safe; same inputs => same causal features)
    nrows = len(df)
    first_ts = str(df.index[0]) if nrows else ''
    last_ts = str(df.index[-1]) if nrows else ''
    last_close = float(df['close'].iloc[-1]) if nrows and 'close' in df.columns else None
    cache_key = (
        int(nrows), first_ts, last_ts, last_close,
        left, right, float(min_swing_atr), atr_period, ema_fast, ema_slow, rsi_period, adx_period,
        tuple(int(x) for x in vol_windows), float(cfg.get('bos_atr_buffer', 0.10)), str(feature_set),
    )
    cache = globals().setdefault('_MS_FEATURE_CACHE', {})
    cached = cache.get(cache_key)
    if cached is not None:
        return FeatureBundle(features=cached.features.copy(), structure=cached.structure.copy(), swings=cached.swings.copy())

    swings = detect_confirmed_swings(df, left=left, right=right, min_swing_atr=min_swing_atr, atr_period=atr_period)
    st = structure_state(df, swings, atr_period=atr_period, bos_atr_buffer=float(cfg.get('bos_atr_buffer', 0.10)))
    close = df['close'].astype(float)
    open_ = df['open'].astype(float)
    high = df['high'].astype(float)
    low = df['low'].astype(float)
    volume = df['volume'].astype(float) if 'volume' in df.columns else pd.Series(np.nan, index=df.index)
    atr = _atr(df, atr_period)
    log_close = np.log(close.replace(0,np.nan))
    ret1 = log_close.diff()

    feat = pd.DataFrame(index=df.index)
    feat['ret_1'] = ret1
    feat['ret_4'] = log_close.diff(4)
    feat['ret_12'] = log_close.diff(12)
    feat['ret_24'] = log_close.diff(24)
    feat['body_pct'] = (close - open_) / open_.replace(0,np.nan)
    feat['range_pct'] = (high - low) / close.replace(0,np.nan)
    feat['close_pos'] = ((close - low) / (high - low).replace(0,np.nan)).clip(0,1)
    feat['atr_pct'] = atr / close.replace(0,np.nan)
    feat['ema_fast_dist'] = close / close.ewm(span=ema_fast, adjust=False).mean() - 1
    feat['ema_slow_dist'] = close / close.ewm(span=ema_slow, adjust=False).mean() - 1
    feat['ema_slope'] = close.ewm(span=ema_fast, adjust=False).mean().pct_change(4)
    feat['rsi'] = _rsi(close, rsi_period) / 100.0
    feat['adx'] = _adx(df, adx_period) / 100.0
    for w in vol_windows:
        rv = ret1.rolling(w).std()
        feat[f'rv_{w}'] = rv
        feat[f'range_mean_{w}'] = feat['range_pct'].rolling(w).mean()
    feat['vol_z_24'] = (volume - volume.rolling(24).mean()) / volume.rolling(24).std().replace(0,np.nan)
    feat['vol_chg_1'] = volume.pct_change().replace([np.inf,-np.inf], np.nan)
    feat['vol_ratio_4_24'] = volume.rolling(4).mean() / volume.rolling(24).mean().replace(0,np.nan)

    # structure features (causal, confirmed-only)
    feat['dist_last_high_atr'] = st['distance_to_last_high_atr']
    feat['dist_last_low_atr'] = st['distance_to_last_low_atr']
    feat['state_uptrend'] = (st['structure_state'] == 'uptrend').astype(float)
    feat['state_downtrend'] = (st['structure_state'] == 'downtrend').astype(float)
    feat['state_range'] = (st['structure_state'] == 'range').astype(float)
    feat['bos_up'] = (st['bos'] == 'bullish_bos').astype(float)
    feat['bos_down'] = (st['bos'] == 'bearish_bos').astype(float)
    feat['mss_up'] = (st['mss'] == 'bullish_mss').astype(float)
    feat['mss_down'] = (st['mss'] == 'bearish_mss').astype(float)
    # recent swing counts (confirmed only by construction)
    conf_high = pd.Series(0.0, index=df.index)
    conf_low = pd.Series(0.0, index=df.index)
    for _, s in swings.iterrows():
        ci = int(s['confirmed_index'])
        if 0 <= ci < len(df):
            if s['kind'] == 'high': conf_high.iloc[ci] += 1.0
            else: conf_low.iloc[ci] += 1.0
    feat['recent_confirmed_high_24'] = conf_high.rolling(24).sum().fillna(0.0)
    feat['recent_confirmed_low_24'] = conf_low.rolling(24).sum().fillna(0.0)
    feat['swing_imbalance_24'] = feat['recent_confirmed_high_24'] - feat['recent_confirmed_low_24']

    # range/compression context
    feat['compression_24_96'] = feat['range_mean_24'] / feat['range_mean_96'].replace(0,np.nan)
    feat['rv_ratio_4_24'] = feat['rv_4'] / feat['rv_24'].replace(0,np.nan)

    feat = feat.replace([np.inf,-np.inf], np.nan)
    # ablation sets (causal subsets)
    fs = str(feature_set or 'full')
    if fs != 'full':
        keep = []
        groups = {
            'price_volume': ['ret_1','ret_4','ret_12','ret_24','body_pct','range_pct','close_pos','vol_z_24','vol_chg_1','vol_ratio_4_24'],
            'structure_only': ['dist_last_high_atr','dist_last_low_atr','state_uptrend','state_downtrend','state_range','bos_up','bos_down','mss_up','mss_down','recent_confirmed_high_24','recent_confirmed_low_24','swing_imbalance_24','compression_24_96'],
            'volatility': [c for c in feat.columns if c.startswith('rv_') or c.startswith('range_mean_') or c in ('atr_pct','compression_24_96','rv_ratio_4_24')],
            'regime': ['state_uptrend','state_downtrend','state_range','adx'],
            'momentum_trend': ['ret_1','ret_4','ret_12','ret_24','ema_fast_dist','ema_slow_dist','ema_slope','rsi','adx'],
            'full_no_hmm': [c for c in feat.columns if not c.startswith('hmm_') and c not in ('regime_state','regime_confidence')],
        }
        if fs == 'full_no_ict':
            keep = [c for c in feat.columns]  # no ICT features exist in this module
        elif fs == 'full_no_regime':
            keep = [c for c in feat.columns if c not in ('state_uptrend','state_downtrend','state_range','adx')]
        elif fs in groups:
            keep = [c for c in groups[fs] if c in feat.columns]
        else:
            keep = list(feat.columns)
        feat = feat[keep].copy()
    out = FeatureBundle(features=feat, structure=st, swings=swings)
    # keep only the most recent entry to bound memory
    cache.clear()
    cache[cache_key] = FeatureBundle(features=out.features.copy(), structure=out.structure.copy(), swings=out.swings.copy())
    return out
