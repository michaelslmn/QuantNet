"""Append-only forecast/outcome ledger for liquidity intelligence."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

FORECAST_COLS = [
    "forecast_id","experiment_id","config_hash","model_version","symbol","exchange","timeframe",
    "timestamp","origin_index","forecast_end","horizon_label","horizon_bars",
    "mid_price","liquidity_score","liquidity_regime","task","model","pred_value","pred_proba","pred_label",
    "confidence","interval_low","interval_high","feature_set","train_start","train_end","n_train","created_at","notes"
]
OUTCOME_COLS = [
    "forecast_id","outcome_timestamp","actual_value","actual_label","matured","censored","hit","error","abs_error","direction_correct","created_at"
]


def _ensure(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy() if df is not None else pd.DataFrame()
    for c in cols:
        if c not in out.columns:
            out[c] = pd.NA
    return out[cols]


def _atomic_write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".parquet", dir=str(path.parent))
    os.close(fd)
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def load_table(path: Path, cols: List[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=cols)
    try:
        df = pd.read_parquet(path)
    except Exception:
        return pd.DataFrame(columns=cols)
    return _ensure(df, cols)


def append_forecasts(path: Path, rows: List[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    new = _ensure(pd.DataFrame(rows), FORECAST_COLS)
    existing = load_table(path, FORECAST_COLS)
    if existing.empty:
        combined = new
    else:
        combined = pd.concat([existing, new], ignore_index=True)
        combined = combined.drop_duplicates(subset=["forecast_id"], keep="first")
    _atomic_write(combined, path)
    return len(combined) - len(existing)


def append_outcomes(path: Path, rows: List[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    new = _ensure(pd.DataFrame(rows), OUTCOME_COLS)
    existing = load_table(path, OUTCOME_COLS)
    if existing.empty:
        combined = new
    else:
        combined = pd.concat([existing, new], ignore_index=True)
        combined = combined.drop_duplicates(subset=["forecast_id"], keep="first")
    _atomic_write(combined, path)
    return len(combined) - len(existing)


def forecast_id(payload: Dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",",":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def join_forecasts_outcomes(forecasts: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    f = _ensure(forecasts, FORECAST_COLS)
    o = _ensure(outcomes, OUTCOME_COLS)
    if f.empty:
        return pd.DataFrame()
    j = f.merge(o, on="forecast_id", how="left", suffixes=("", "_out"))
    return j
