"""Immutable append-only forecast/outcome ledger for sentiment intelligence."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd

FORECAST_COLS = [
    "forecast_id","experiment_id","config_hash","model_version","symbol","timeframe",
    "timestamp","origin_index","forecast_end","horizon_label","horizon_bars",
    "btc_price","task","model","pred_value","pred_proba","pred_label",
    "prob_bullish","prob_bearish","prob_neutral","confidence",
    "interval_low","interval_high","feature_set","source_coverage","data_freshness",
    "train_start","train_end","n_train","created_at","notes",
]
OUTCOME_COLS = [
    "forecast_id","outcome_timestamp","actual_value","actual_label","matured","censored",
    "hit","error","abs_error","direction_correct","created_at",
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


def forecast_id(row: Dict[str, Any]) -> str:
    key = json.dumps({
        "config_hash": row.get("config_hash", ""),
        "model_version": row.get("model_version", ""),
        "timestamp": str(row.get("timestamp", "")),
        "horizon_bars": row.get("horizon_bars", ""),
        "task": row.get("task", ""),
        "model": row.get("model", ""),
        "feature_set": row.get("feature_set", ""),
    }, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def load_table(path: Path, cols: List[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=cols)
    try:
        df = pd.read_parquet(path)
    except Exception:
        return pd.DataFrame(columns=cols)
    return _ensure(df, cols)


def append_forecasts(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    rows = list(rows)
    if not rows:
        return 0
    new = _ensure(pd.DataFrame(rows), FORECAST_COLS)
    if new["forecast_id"].isna().any():
        new["forecast_id"] = new.apply(lambda r: forecast_id(r.to_dict()), axis=1)
    existing = load_table(path, FORECAST_COLS)
    if not existing.empty:
        ids = set(existing["forecast_id"].astype(str))
        new = new.loc[~new["forecast_id"].astype(str).isin(ids)]
    if new.empty:
        return 0
    combined = pd.concat([existing, new], ignore_index=True)
    _atomic_write(_ensure(combined, FORECAST_COLS), path)
    return len(new)


def append_outcomes(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    rows = list(rows)
    if not rows:
        return 0
    new = _ensure(pd.DataFrame(rows), OUTCOME_COLS)
    existing = load_table(path, OUTCOME_COLS)
    if not existing.empty:
        ids = set(existing["forecast_id"].astype(str))
        new = new.loc[~new["forecast_id"].astype(str).isin(ids)]
    if new.empty:
        return 0
    combined = pd.concat([existing, new], ignore_index=True)
    _atomic_write(_ensure(combined, OUTCOME_COLS), path)
    return len(new)


def join_forecasts_outcomes(forecasts: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    if forecasts is None or forecasts.empty:
        return pd.DataFrame()
    f = _ensure(forecasts, FORECAST_COLS)
    o = _ensure(outcomes, OUTCOME_COLS)
    if o.empty:
        return f
    return f.merge(o, on="forecast_id", how="left", suffixes=("", "_out"))
