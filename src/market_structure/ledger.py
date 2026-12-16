"""Immutable forecast/outcome ledger for market-structure intelligence.

Forecast rows are written once at origin. Outcomes are appended later after
maturity. Existing rows are never mutated.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

FORECAST_COLS = [
    'forecast_id','experiment_id','config_hash','model_version','symbol','timeframe',
    'timestamp','origin_index','forecast_end','horizon_label','horizon_bars',
    'btc_price','task','model','pred_value','pred_proba','pred_label','confidence',
    'interval_low','interval_high','regime_state','structure_state','volatility_bucket','feature_set',
    'train_start','train_end','n_train','created_at','notes'
]
OUTCOME_COLS = [
    'forecast_id','outcome_timestamp','actual_value','actual_label','matured','censored',
    'hit','error','abs_error','direction_correct','created_at'
]


def _ensure(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy() if df is not None else pd.DataFrame()
    for c in cols:
        if c not in out.columns:
            out[c] = np.nan
    return out[cols]


def _atomic_write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix='.tmp', dir=str(path.parent))
    try:
        os.close(fd)
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try: os.remove(tmp)
            except OSError: pass


def forecast_id(row: Dict[str, Any]) -> str:
    key = '|'.join(str(row.get(k,'')) for k in ['config_hash','model_version','timestamp','horizon_bars','task','model','feature_set'])
    return hashlib.sha256(key.encode('utf-8')).hexdigest()[:20]


def load_table(path: Path, cols: List[str]) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=cols)
    try:
        df = pd.read_parquet(path)
    except Exception:
        return pd.DataFrame(columns=cols)
    return _ensure(df, cols)


def append_forecasts(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    new = pd.DataFrame(list(rows))
    if new.empty:
        return 0
    new = _ensure(new, FORECAST_COLS)
    if 'forecast_id' not in new.columns or new['forecast_id'].isna().any():
        new['forecast_id'] = new.apply(lambda r: forecast_id(r.to_dict()), axis=1)
    existing = load_table(path, FORECAST_COLS)
    if not existing.empty:
        merged = new.merge(existing[['forecast_id']], on='forecast_id', how='left', indicator=True)
        new = merged[merged['_merge'] == 'left_only'].drop(columns=['_merge'])
        new = _ensure(new, FORECAST_COLS)
    if new.empty:
        return 0
    combined = pd.concat([existing, new], ignore_index=True)
    _atomic_write(_ensure(combined, FORECAST_COLS), path)
    return len(new)


def append_outcomes(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    new = pd.DataFrame(list(rows))
    if new.empty:
        return 0
    new = _ensure(new, OUTCOME_COLS)
    existing = load_table(path, OUTCOME_COLS)
    if not existing.empty:
        merged = new.merge(existing[['forecast_id']], on='forecast_id', how='left', indicator=True)
        new = merged[merged['_merge'] == 'left_only'].drop(columns=['_merge'])
        new = _ensure(new, OUTCOME_COLS)
    if new.empty:
        return 0
    combined = pd.concat([existing, new], ignore_index=True)
    _atomic_write(_ensure(combined, OUTCOME_COLS), path)
    return len(new)


def join_forecasts_outcomes(forecasts: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    if forecasts is None or forecasts.empty:
        return pd.DataFrame()
    f = forecasts.copy()
    o = outcomes.copy() if outcomes is not None else pd.DataFrame(columns=OUTCOME_COLS)
    if o.empty:
        for c in OUTCOME_COLS:
            if c != 'forecast_id' and c not in f.columns:
                f[c] = np.nan
        return f
    return f.merge(o, on='forecast_id', how='left', suffixes=('', '_out'))
