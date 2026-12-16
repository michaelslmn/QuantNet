"""Causal forward targets for market structure / price action intelligence.

Targets are computed from future windows only and must be evaluated after maturity.
No target is used as a feature.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .structure import _atr, detect_confirmed_swings


def build_targets(df: pd.DataFrame, horizons: List[int], cfg: Dict[str, any] | None = None) -> pd.DataFrame:
    cfg = cfg or {}
    atr_period = int(cfg.get('atr_period', 14))
    left = int(cfg.get('swing_left_bars', 2))
    right = int(cfg.get('swing_right_bars', 2))
    min_swing_atr = float(cfg.get('min_swing_atr', 0.25))
    target_atr = float(cfg.get('target_atr_multiple', 1.0))
    reversal_atr = float(cfg.get('reversal_min_move_atr', 1.0))
    neutral_bps = float(cfg.get('neutral_band_bps', 5.0)) / 10000.0

    nrows = len(df)
    first_ts = str(df.index[0]) if nrows else ''
    last_ts = str(df.index[-1]) if nrows else ''
    last_close = float(df['close'].iloc[-1]) if nrows and 'close' in df.columns else None
    cache_key = (nrows, first_ts, last_ts, last_close, tuple(int(h) for h in horizons), atr_period, left, right, float(min_swing_atr), float(target_atr), float(reversal_atr), float(neutral_bps))
    cache = globals().setdefault('_MS_TARGET_CACHE', {})
    cached = cache.get(cache_key)
    if cached is not None:
        return cached.copy()

    high = df['high'].astype(float).to_numpy()
    low = df['low'].astype(float).to_numpy()
    close = df['close'].astype(float).to_numpy()
    open_ = df['open'].astype(float).to_numpy()
    atr = _atr(df, atr_period).to_numpy(dtype=float)
    swings = detect_confirmed_swings(df, left=left, right=right, min_swing_atr=min_swing_atr, atr_period=atr_period)
    n = len(df)

    # swing presence by pivot index
    swing_high_at = np.zeros(n, dtype=bool)
    swing_low_at = np.zeros(n, dtype=bool)
    if not swings.empty:
        idxs = swings['index'].to_numpy(dtype=int)
        kinds = swings['kind'].astype(str).to_numpy()
        valid = (idxs >= 0) & (idxs < n)
        idxs = idxs[valid]; kinds = kinds[valid]
        swing_high_at[idxs[kinds == 'high']] = True
        swing_low_at[idxs[kinds == 'low']] = True
    csh = np.concatenate([[0], np.cumsum(swing_high_at.astype(np.int32))])
    csl = np.concatenate([[0], np.cumsum(swing_low_at.astype(np.int32))])

    # confirmed swings for last-res/sup pointer
    if not swings.empty:
        conf = swings.sort_values(['confirmed_index', 'index'])
        conf_idx = conf['confirmed_index'].to_numpy(dtype=int)
        conf_kind = conf['kind'].astype(str).to_numpy()
        conf_price = conf['price'].to_numpy(dtype=float)
    else:
        conf_idx = np.array([], dtype=int)
        conf_kind = np.array([], dtype=object)
        conf_price = np.array([], dtype=float)

    # precompute trailing 24-bar range stats (causal)
    trail_range = (high - low)
    # rolling mean of last 24 bars including current
    tr_mean = pd.Series(trail_range).rolling(24, min_periods=1).mean().to_numpy(dtype=float)
    prior_high_24 = pd.Series(high).rolling(24, min_periods=1).max().to_numpy(dtype=float)
    prior_low_24 = pd.Series(low).rolling(24, min_periods=1).min().to_numpy(dtype=float)

    # trailing return mean abs for accel (approx using close-to-close)
    ret1 = np.zeros(n, dtype=float)
    ret1[1:] = np.abs(np.log(np.where(close[1:] > 0, close[1:], np.nan) / np.where(close[:-1] > 0, close[:-1], np.nan)))
    trail_ret_mean = pd.Series(ret1).rolling(24, min_periods=2).mean().to_numpy(dtype=float)

    out = pd.DataFrame(index=df.index)
    for h in horizons:
        colp = f'h{h}'
        up_hit = np.full(n, np.nan)
        down_hit = np.full(n, np.nan)
        swing_high = np.full(n, np.nan)
        swing_low = np.full(n, np.nan)
        up_time = np.full(n, np.nan)
        down_time = np.full(n, np.nan)
        range_exp = np.full(n, np.nan)
        range_con = np.full(n, np.nan)
        brk_fail = np.full(n, np.nan)
        sup_break = np.full(n, np.nan)
        res_break = np.full(n, np.nan)
        accel = np.full(n, np.nan)
        exhaust = np.full(n, np.nan)
        t_target = np.full(n, np.nan)
        t_reversal = np.full(n, np.nan)
        dir_up = np.full(n, np.nan)
        struct_up = np.full(n, np.nan)
        struct_down = np.full(n, np.nan)
        struct_shift = np.full(n, np.nan)
        maturity = np.zeros(n, dtype=bool)

        p = 0
        last_res = np.nan
        last_sup = np.nan
        for i in range(n):
            while p < len(conf_idx) and conf_idx[p] <= i:
                if conf_kind[p] == 'high':
                    last_res = float(conf_price[p])
                else:
                    last_sup = float(conf_price[p])
                p += 1

            end = i + h
            if end >= n:
                continue
            maturity[i] = True
            c0 = close[i]
            a0 = atr[i]
            if not np.isfinite(a0) or a0 <= 0 or not np.isfinite(c0) or c0 <= 0:
                continue
            fut_h = high[i+1:end+1]
            fut_l = low[i+1:end+1]
            fut_c = close[i+1:end+1]

            up_level = c0 + target_atr * a0
            down_level = c0 - target_atr * a0
            up_idx = np.where(fut_h >= up_level)[0]
            down_idx = np.where(fut_l <= down_level)[0]
            up_hit[i] = 1.0 if len(up_idx) else 0.0
            down_hit[i] = 1.0 if len(down_idx) else 0.0

            # future swing formation in (i, i+h]
            swing_high[i] = 1.0 if (csh[end+1] - csh[i+1] > 0) else 0.0
            swing_low[i] = 1.0 if (csl[end+1] - csl[i+1] > 0) else 0.0

            up_time[i] = float(up_idx[0] + 1) if len(up_idx) else np.nan
            down_time[i] = float(down_idx[0] + 1) if len(down_idx) else np.nan
            candidates = []
            if len(up_idx): candidates.append(int(up_idx[0] + 1))
            if len(down_idx): candidates.append(int(down_idx[0] + 1))
            t_target[i] = float(min(candidates)) if candidates else float(h)
            ret = float(np.log(fut_c[-1] / c0)) if fut_c[-1] > 0 else np.nan
            if np.isfinite(ret):
                dir_up[i] = 1.0 if ret > neutral_bps else (0.0 if ret < -neutral_bps else np.nan)

            base = float(tr_mean[i]) if np.isfinite(tr_mean[i]) and tr_mean[i] > 0 else float(high[i] - low[i])
            if base > 0:
                ratio = float((fut_h.max() - fut_l.min()) / base)
                range_exp[i] = 1.0 if ratio >= 1.5 else 0.0
                range_con[i] = 1.0 if ratio <= 0.75 else 0.0

            prior_high = float(prior_high_24[i])
            prior_low = float(prior_low_24[i])
            broke_up = fut_h > prior_high
            broke_down = fut_l < prior_low
            fail_up = False
            fail_down = False
            if broke_up.any():
                j = int(np.where(broke_up)[0][0])
                if j + 1 < len(fut_c) and np.any(fut_c[j+1:] < prior_high):
                    fail_up = True
            if broke_down.any():
                j = int(np.where(broke_down)[0][0])
                if j + 1 < len(fut_c) and np.any(fut_c[j+1:] > prior_low):
                    fail_down = True
            brk_fail[i] = 1.0 if (fail_up or fail_down) else 0.0

            if np.isfinite(last_res):
                res_break[i] = 1.0 if float(fut_c.max()) > last_res + 0.05 * a0 else 0.0
            if np.isfinite(last_sup):
                sup_break[i] = 1.0 if float(fut_c.min()) < last_sup - 0.05 * a0 else 0.0

            trm = float(trail_ret_mean[i]) if np.isfinite(trail_ret_mean[i]) else np.nan
            if np.isfinite(trm) and trm > 0:
                fut_prev = np.concatenate([[c0], fut_c[:-1]])
                fut_prev = np.where(fut_prev > 0, fut_prev, np.nan)
                fut_ret_mean = float(np.nanmean(np.abs(np.log(np.where(fut_c > 0, fut_c, np.nan) / fut_prev))))
                accel[i] = 1.0 if (np.isfinite(fut_ret_mean) and fut_ret_mean > 1.5 * trm) else 0.0
            else:
                accel[i] = 0.0

            up_move = float(fut_h.max() - c0)
            down_move = float(c0 - fut_l.min())
            ex = 0.0
            if up_move >= reversal_atr * a0:
                peak_pos = int(np.argmax(fut_h))
                after = fut_l[peak_pos:]
                if len(after) and (float(fut_h.max()) - float(after.min())) >= 0.5 * up_move:
                    ex = 1.0
            if down_move >= reversal_atr * a0:
                trough_pos = int(np.argmin(fut_l))
                after = fut_h[trough_pos:]
                if len(after) and (float(after.max()) - float(fut_l.min())) >= 0.5 * down_move:
                    ex = 1.0
            exhaust[i] = ex

            rev_t = np.nan
            peak = c0
            peaked = False
            for k in range(len(fut_h)):
                fh = float(fut_h[k]); fl = float(fut_l[k])
                if fh >= c0 + reversal_atr * a0:
                    peaked = True
                    peak = max(peak, fh)
                if peaked and fl <= peak - reversal_atr * a0:
                    rev_t = k + 1
                    break
            if not np.isfinite(rev_t):
                trough = c0; troughed = False
                for k in range(len(fut_l)):
                    fh = float(fut_h[k]); fl = float(fut_l[k])
                    if fl <= c0 - reversal_atr * a0:
                        troughed = True
                        trough = min(trough, fl)
                    if troughed and fh >= trough + reversal_atr * a0:
                        rev_t = k + 1
                        break
            t_reversal[i] = float(rev_t) if np.isfinite(rev_t) else float(h)

            up_break = bool(np.isfinite(last_res) and float(fut_c.max()) > last_res + 0.05 * a0)
            down_break = bool(np.isfinite(last_sup) and float(fut_c.min()) < last_sup - 0.05 * a0)
            struct_up[i] = 1.0 if up_break else 0.0
            struct_down[i] = 1.0 if down_break else 0.0
            struct_shift[i] = 1.0 if (up_break or down_break) else 0.0

        out[f'target_up_{colp}'] = up_hit
        out[f'target_down_{colp}'] = down_hit
        out[f'swing_high_{colp}'] = swing_high
        out[f'swing_low_{colp}'] = swing_low
        out[f'time_to_up_{colp}'] = up_time
        out[f'time_to_down_{colp}'] = down_time
        out[f'time_to_target_{colp}'] = t_target
        out[f'time_to_target_censored_{colp}'] = np.where(np.isfinite(t_target) & (t_target >= h) & (up_hit == 0) & (down_hit == 0), 1.0, 0.0)
        out[f'range_expansion_{colp}'] = range_exp
        out[f'range_contraction_{colp}'] = range_con
        out[f'breakout_failure_{colp}'] = brk_fail
        out[f'support_breakdown_{colp}'] = sup_break
        out[f'resistance_breakout_{colp}'] = res_break
        out[f'acceleration_{colp}'] = accel
        out[f'exhaustion_{colp}'] = exhaust
        out[f'time_to_reversal_{colp}'] = t_reversal
        out[f'reversal_censored_{colp}'] = np.where(np.isfinite(t_reversal) & (t_reversal >= h), 1.0, 0.0)
        out[f'dir_up_{colp}'] = dir_up
        out[f'structure_break_up_{colp}'] = struct_up
        out[f'structure_break_down_{colp}'] = struct_down
        out[f'structure_shift_{colp}'] = struct_shift
        out[f'mature_{colp}'] = maturity
    cache.clear(); cache[cache_key] = out.copy()
    return out
