"""Chronological walk-forward engine for market-structure intelligence.

Forecasts are generated at origin t using only rows <= t. Labels use future windows
only for matured outcomes and are purged by horizon embargo from training.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..config import load_config
from .config import MarketStructureSettings, settings_from_config
from .features import build_feature_bundle
from .ledger import append_forecasts, append_outcomes, forecast_id, load_table, join_forecasts_outcomes, FORECAST_COLS, OUTCOME_COLS
from .models import available_models, fit_model, predict_model
from .targets import build_targets


@dataclass
class MSResult:
    settings: MarketStructureSettings
    forecasts: pd.DataFrame
    outcomes: pd.DataFrame
    joined: pd.DataFrame
    metrics: pd.DataFrame
    failures: List[Dict[str, Any]] = field(default_factory=list)


TASK_KIND = {
    'swing_high': 'classification',
    'swing_low': 'classification',
    'structure_break_up': 'classification',
    'structure_break_down': 'classification',
    'structure_shift': 'classification',
    'range_expansion': 'classification',
    'range_contraction': 'classification',
    'breakout_failure': 'classification',
    'support_breakdown': 'classification',
    'resistance_breakout': 'classification',
    'price_acceleration': 'classification',
    'price_exhaustion': 'classification',
    'time_to_target': 'regression',
    'time_to_reversal': 'regression',
}


def _target_column(task: str, h: int) -> str:
    colp = f'h{h}'
    mapping = {
        'swing_high': f'swing_high_{colp}',
        'swing_low': f'swing_low_{colp}',
        'structure_break_up': f'structure_break_up_{colp}',
        'structure_break_down': f'structure_break_down_{colp}',
        'structure_shift': f'structure_shift_{colp}',
        'range_expansion': f'range_expansion_{colp}',
        'range_contraction': f'range_contraction_{colp}',
        'breakout_failure': f'breakout_failure_{colp}',
        'support_breakdown': f'support_breakdown_{colp}',
        'resistance_breakout': f'resistance_breakout_{colp}',
        'price_acceleration': f'acceleration_{colp}',
        'price_exhaustion': f'exhaustion_{colp}',
        'time_to_target': f'time_to_target_{colp}',
        'time_to_reversal': f'time_to_reversal_{colp}',
    }
    return mapping[task]


def _candidate_models(settings: MarketStructureSettings) -> List[str]:
    avail = available_models()
    out = []
    for m in settings.enabled_models:
        if avail.get(m, False):
            out.append(m)
    if 'baseline' not in out:
        out.insert(0,'baseline')
    return out


def run_walk_forward(
    df: pd.DataFrame,
    settings: Optional[MarketStructureSettings] = None,
    *,
    max_origins: Optional[int] = None,
    persist: bool = True,
    ledger_path: Optional[Path] = None,
    outcomes_path: Optional[Path] = None,
    feature_set: str = 'full',
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> MSResult:
    settings = settings or settings_from_config(load_config())
    if progress_callback is not None:
        try:
            progress_callback(0, 0, "Preparing features/structure...")
        except Exception:
            pass
    bundle = build_feature_bundle(df, {**settings.structure, **settings.features}, feature_set=feature_set)
    feats = bundle.features.copy()
    structure = bundle.structure.copy()
    horizons = [h.bars for h in settings.horizons]
    if progress_callback is not None:
        try:
            progress_callback(0, 0, "Building targets...")
        except Exception:
            pass
    targets = build_targets(df, horizons, {**settings.structure, **settings.targets, **settings.features})
    if progress_callback is not None:
        try:
            progress_callback(0, 0, "Preparing walk-forward windows...")
        except Exception:
            pass

    # align
    feats = feats.loc[df.index]
    structure = structure.loc[df.index]
    targets = targets.loc[df.index]

    max_h = max(horizons)
    n = len(df)
    initial = int(settings.walk_forward['initial_train_bars'])
    step = int(settings.walk_forward['forecast_every_bars'])
    refit = int(settings.walk_forward['refit_every_bars'])
    max_o = int(max_origins or settings.walk_forward['max_origins'])
    embargo = int(settings.walk_forward.get('embargo_bars') or max_h)

    origins = list(range(initial, n - max_h - 1, step))
    if len(origins) > max_o:
        # keep most recent origins
        origins = origins[-max_o:]

    models = _candidate_models(settings)
    feature_cols = [c for c in feats.columns if feats[c].notna().sum() > initial//2]
    forecast_rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    fitted_cache: Dict[tuple, Any] = {}
    train_cache: Dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    total_origins = len(origins)

    X_all = feats[feature_cols].to_numpy(dtype=float, copy=False)
    close_all = df['close'].astype(float).to_numpy()
    struct_all = structure['structure_state'].astype(str).to_numpy() if 'structure_state' in structure.columns else np.array(['unknown']*n, dtype=object)
    rv_all = feats['rv_24'].to_numpy(dtype=float) if 'rv_24' in feats.columns else np.full(n, np.nan)
    adx_all = feats['adx'].to_numpy(dtype=float) if 'adx' in feats.columns else np.full(n, np.nan)
    state_range_all = feats['state_range'].to_numpy(dtype=float) if 'state_range' in feats.columns else np.full(n, np.nan)
    target_arrays: Dict[str, np.ndarray] = {c: pd.to_numeric(targets[c], errors='coerce').to_numpy(dtype=float) for c in targets.columns}
    mature_arrays: Dict[int, np.ndarray] = {h.bars: targets[f'mature_h{h.bars}'].to_numpy(dtype=bool) for h in settings.horizons if f'mature_h{h.bars}' in targets.columns}

    for oi, origin in enumerate(origins):
        origin_ts = df.index[origin]
        try:
            bucket = origin // refit
            fit_origin = min(origin, bucket * refit)
            if fit_origin < initial:
                fit_origin = min(origin, initial)
            fit_train_end = fit_origin - embargo
            if fit_train_end < 200:
                continue

            rv = float(rv_all[origin]) if np.isfinite(rv_all[origin]) else np.nan
            rv_hist = rv_all[max(0, origin-500):origin+1]
            rv_hist = rv_hist[np.isfinite(rv_hist)]
            if len(rv_hist) >= 50 and np.isfinite(rv):
                q = float((rv_hist <= rv).mean())
                vol_bucket = 'high' if q >= 0.67 else ('low' if q <= 0.33 else 'mid')
            else:
                vol_bucket = 'unknown'
            adx_v = float(adx_all[origin]) if np.isfinite(adx_all[origin]) else np.nan
            is_range = (np.isfinite(state_range_all[origin]) and float(state_range_all[origin]) >= 0.5)
            regime_state = ('trend' if (adx_v >= 0.20 or not is_range) else 'range') if np.isfinite(adx_v) else ('range' if is_range else 'unknown')
            X_pred = X_all[origin:origin+1]
            origin_price = float(close_all[origin])
            structure_state = str(struct_all[origin])

            for h in settings.horizons:
                mature_mask = mature_arrays.get(h.bars)
                if mature_mask is None:
                    continue
                for task, kind in TASK_KIND.items():
                    y_col = _target_column(task, h.bars)
                    y_all = target_arrays.get(y_col)
                    if y_all is None:
                        continue
                    tr_key = (bucket, h.bars, task, fit_train_end, settings.walk_forward.get('train_window','expanding'), int(settings.walk_forward.get('max_train_bars') or 0))
                    tr_cached = train_cache.get(tr_key)
                    if tr_cached is None:
                        valid = mature_mask[:fit_train_end+1] & np.isfinite(y_all[:fit_train_end+1])
                        tr_idx = np.flatnonzero(valid)
                        if settings.walk_forward.get('train_window','expanding') == 'rolling':
                            max_train = settings.walk_forward.get('max_train_bars') or settings.walk_forward['initial_train_bars']
                            tr_idx = tr_idx[tr_idx >= max(0, fit_train_end - int(max_train) + 1)]
                        if len(tr_idx) < 200:
                            train_cache[tr_key] = (np.array([], dtype=int), np.array([], dtype=float))
                            continue
                        ytr = y_all[tr_idx]
                        if kind == 'classification' and np.unique(ytr).size < 2:
                            train_cache[tr_key] = (np.array([], dtype=int), np.array([], dtype=float))
                            continue
                        train_cache[tr_key] = (tr_idx, ytr)
                        tr_cached = train_cache[tr_key]
                    tr_idx, ytr = tr_cached
                    if len(tr_idx) < 200:
                        continue
                    Xtr = X_all[tr_idx]
                    for model_id in models:
                        try:
                            cache_key = (bucket, h.bars, task, model_id, int(tr_idx[0]), int(tr_idx[-1]), len(tr_idx), feature_set)
                            model_obj = fitted_cache.get(cache_key)
                            if model_obj is None:
                                model_obj = fit_model(model_id, kind, settings.models.get(model_id, {}), Xtr, ytr)
                                fitted_cache[cache_key] = model_obj
                            pred, proba = predict_model(model_obj, kind, X_pred)
                            pred_v = float(pred[0])
                            prob_v = float(proba[0]) if proba is not None and len(proba) else (pred_v if kind=='classification' else np.nan)
                            row = {
                                'experiment_id': f'ms_{settings.config_hash()}',
                                'config_hash': settings.config_hash(),
                                'model_version': f'{model_id}:{settings.config_hash()}',
                                'symbol': settings.symbol,
                                'timeframe': settings.timeframe,
                                'timestamp': pd.Timestamp(origin_ts),
                                'origin_index': int(origin),
                                'forecast_end': pd.Timestamp(df.index[min(origin+h.bars, n-1)]),
                                'horizon_label': h.label,
                                'horizon_bars': int(h.bars),
                                'btc_price': origin_price,
                                'task': task,
                                'model': model_id,
                                'pred_value': pred_v,
                                'pred_proba': prob_v,
                                'pred_label': ('yes' if (prob_v>=0.5) else 'no') if kind=='classification' else str(pred_v),
                                'confidence': float(max(prob_v, 1-prob_v)) if kind=='classification' and np.isfinite(prob_v) else np.nan,
                                'interval_low': np.nan,
                                'interval_high': np.nan,
                                'regime_state': regime_state,
                                'structure_state': structure_state,
                                'volatility_bucket': vol_bucket,
                                'feature_set': str(feature_set),
                                'train_start': pd.Timestamp(df.index[int(tr_idx[0])]),
                                'train_end': pd.Timestamp(df.index[int(tr_idx[-1])]),
                                'n_train': int(len(tr_idx)),
                                'created_at': pd.Timestamp(datetime.now(timezone.utc)),
                                'notes': 'causal_walk_forward',
                            }
                            row['forecast_id'] = forecast_id(row)
                            forecast_rows.append(row)
                        except Exception as e:
                            failures.append({'origin': str(origin_ts), 'task':task, 'horizon':h.label, 'model':model_id, 'error':str(e)})
                            continue
        finally:
            if progress_callback is not None:
                try:
                    progress_callback(oi + 1, total_origins, str(origin_ts))
                except Exception:
                    pass

    forecasts = pd.DataFrame(forecast_rows)
    led_path = Path(ledger_path) if ledger_path else settings.ledger_path()
    out_path = Path(outcomes_path) if outcomes_path else settings.outcomes_path()
    if not forecasts.empty:
        forecasts = forecasts.drop_duplicates(subset=['forecast_id']).reset_index(drop=True)
        if persist:
            append_forecasts(led_path, forecasts.to_dict('records'))

    # outcomes for matured forecasts in this dataset (vectorized join by origin index)
    stored = load_table(led_path, FORECAST_COLS) if persist else forecasts.copy()
    if stored is None or stored.empty:
        stored = forecasts.copy()
    outcomes_rows = []
    existing_outcome_ids = set()
    if persist and out_path.exists():
        try:
            existing_out = load_table(out_path, OUTCOME_COLS)
            if not existing_out.empty and 'forecast_id' in existing_out.columns:
                existing_outcome_ids = set(existing_out['forecast_id'].astype(str))
        except Exception:
            existing_outcome_ids = set()
    if not stored.empty:
        stored2 = stored.copy()
        stored2['timestamp'] = pd.to_datetime(stored2['timestamp'], utc=True, errors='coerce')
        idx_map = {pd.Timestamp(ts): i for i, ts in enumerate(pd.to_datetime(df.index, utc=True))}
        stored2['_origin_idx'] = stored2['timestamp'].map(idx_map)
        stored2 = stored2[stored2['_origin_idx'].notna()].copy()
        if existing_outcome_ids:
            stored2 = stored2[~stored2['forecast_id'].astype(str).isin(existing_outcome_ids)].copy()
        if not stored2.empty:
            stored2['_origin_idx'] = stored2['_origin_idx'].astype(int)
            stored2['horizon_bars'] = pd.to_numeric(stored2['horizon_bars'], errors='coerce')
            stored2 = stored2[stored2['horizon_bars'].notna()].copy()
            stored2['horizon_bars'] = stored2['horizon_bars'].astype(int)
            # evaluate by (task,horizon)
            groups = stored2.groupby(['task','horizon_bars'], dropna=False)
            for (task, h), grp in groups:
                task = str(task); h = int(h)
                if task not in TASK_KIND:
                    continue
                y_col = _target_column(task, h)
                mature_col = f'mature_h{h}'
                if y_col not in targets.columns or mature_col not in targets.columns:
                    continue
                origins_idx = grp['_origin_idx'].to_numpy(dtype=int)
                valid = (origins_idx >= 0) & (origins_idx < len(targets))
                grp = grp.loc[valid].copy(); origins_idx = origins_idx[valid]
                if grp.empty:
                    continue
                matured = targets[mature_col].iloc[origins_idx].to_numpy(dtype=bool)
                actual = pd.to_numeric(targets[y_col].iloc[origins_idx], errors='coerce').to_numpy(dtype=float)
                keep = matured & np.isfinite(actual)
                grp = grp.loc[keep].copy(); origins_idx = origins_idx[keep]; actual = actual[keep]
                if grp.empty:
                    continue
                pred_p = pd.to_numeric(grp['pred_proba'], errors='coerce').to_numpy(dtype=float)
                pred_v = pd.to_numeric(grp['pred_value'], errors='coerce').to_numpy(dtype=float)
                kind = TASK_KIND[task]
                hit = np.full(len(grp), np.nan)
                err = np.full(len(grp), np.nan)
                abs_err = np.full(len(grp), np.nan)
                dir_correct = np.full(len(grp), np.nan)
                if kind == 'classification':
                    m = np.isfinite(pred_p)
                    hit[m] = ((pred_p[m] >= 0.5) == (actual[m] >= 0.5)).astype(float)
                    err[m] = pred_p[m] - actual[m]
                    abs_err[m] = np.abs(err[m])
                    dir_correct[m] = hit[m]
                else:
                    m = np.isfinite(pred_v)
                    err[m] = pred_v[m] - actual[m]
                    abs_err[m] = np.abs(err[m])
                out_ts = [pd.Timestamp(df.index[min(int(o)+h, len(df)-1)]) for o in origins_idx]
                censored = np.zeros(len(grp), dtype=bool)
                if task == 'time_to_target':
                    ccol = f'time_to_target_censored_h{h}'
                    if ccol in targets.columns:
                        censored = targets[ccol].iloc[origins_idx].fillna(False).astype(bool).to_numpy()
                elif task == 'time_to_reversal':
                    ccol = f'reversal_censored_h{h}'
                    if ccol in targets.columns:
                        censored = targets[ccol].iloc[origins_idx].fillna(False).astype(bool).to_numpy()
                part = pd.DataFrame({
                    'forecast_id': grp['forecast_id'].astype(str).to_numpy(),
                    'outcome_timestamp': out_ts,
                    'actual_value': actual.astype(float),
                    'actual_label': [str(x) for x in actual],
                    'matured': True,
                    'censored': censored.astype(bool),
                    'hit': hit,
                    'error': err,
                    'abs_error': abs_err,
                    'direction_correct': dir_correct,
                    'created_at': pd.Timestamp(datetime.now(timezone.utc)),
                })
                outcomes_rows.extend(part.to_dict('records'))
    outcomes = pd.DataFrame(outcomes_rows)
    if not outcomes.empty:
        outcomes = outcomes.drop_duplicates(subset=['forecast_id']).reset_index(drop=True)
        if persist:
            append_outcomes(out_path, outcomes.to_dict('records'))

    stored_f = load_table(led_path, FORECAST_COLS) if persist else (forecasts if not forecasts.empty else pd.DataFrame(columns=FORECAST_COLS))
    stored_o = load_table(out_path, OUTCOME_COLS) if persist else outcomes
    joined = join_forecasts_outcomes(stored_f, stored_o)
    metrics = pd.DataFrame()
    try:
        from .evaluation import score_frame
        metrics = score_frame(joined)
    except Exception:
        metrics = pd.DataFrame()

    return MSResult(settings=settings, forecasts=stored_f, outcomes=stored_o, joined=joined, metrics=metrics, failures=failures)


def forecast_latest(df: pd.DataFrame, settings: Optional[MarketStructureSettings] = None) -> MSResult:
    # generate only latest origin
    settings = settings or settings_from_config(load_config())
    n = len(df)
    max_h = settings.max_horizon_bars
    initial = int(settings.walk_forward['initial_train_bars'])
    origin = n - max_h - 2
    if origin < initial:
        origin = n - 2
    if origin < 200:
        return MSResult(settings=settings, forecasts=pd.DataFrame(), outcomes=pd.DataFrame(), joined=pd.DataFrame(), metrics=pd.DataFrame(), failures=[{'error':'insufficient history'}])
    return run_walk_forward(df, settings=settings, max_origins=1)
