"""Append-only forecast and outcome ledgers for expected high-low ranges.

A forecast is written once at its causal origin.  Its realised high/low outcome
is written later to a separate table only when the full horizon has closed.
Appending the same content again is a no-op; changing an existing row is an
error.  Nothing is ever overwritten.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .config import ExpectedRangeSettings

PREDICTION_SCHEMA_VERSION = "expected-range-predictions-1.0"
OUTCOME_SCHEMA_VERSION = "expected-range-outcomes-1.0"

PREDICTION_COLUMNS: tuple[str, ...] = (
    "prediction_id",
    "experiment_id",
    "created_at",
    "timestamp",
    "origin_index",
    "forecast_end",
    "btc_price",
    "horizon_label",
    "horizon_bars",
    "expected_high",
    "expected_low",
    "expected_median",
    "upper_log",
    "lower_log",
    "median_log",
    "raw_upper_log",
    "raw_lower_log",
    "raw_median_log",
    "range_width_pct",
    "conformal_correction",
    "calibrated",
    "target_coverage",
    "lower_quantile",
    "median_quantile",
    "upper_quantile",
    "selected_method",
    "candidate_bounds_json",
    "candidate_scores_json",
    "selection_reason",
    "market_regime",
    "vol_regime",
    "regime_adjustment_json",
    "atr_pct",
    "expected_sigma_h",
    "model_version",
    "config_hash",
    "refit_index",
    "refit_timestamp",
    "train_start",
    "train_end",
    "n_train",
    "n_validation",
    "schema_version",
)

OUTCOME_COLUMNS: tuple[str, ...] = (
    "prediction_id",
    "experiment_id",
    "horizon_label",
    "horizon_bars",
    "origin_timestamp",
    "outcome_timestamp",
    "attached_at",
    "actual_high",
    "actual_low",
    "actual_high_log",
    "actual_low_log",
    "actual_end_close",
    "upper_hit",
    "lower_hit",
    "joint_hit",
    "interval_score",
    "upper_interval_score",
    "lower_interval_score",
    "range_width_pct",
    "lower_log",
    "upper_log",
    "calibrated",
    "selected_method",
    "market_regime",
    "vol_regime",
    "schema_version",
)

_NUMERIC_PREDICTION_COLUMNS = (
    "origin_index",
    "horizon_bars",
    "btc_price",
    "expected_high",
    "expected_low",
    "expected_median",
    "upper_log",
    "lower_log",
    "median_log",
    "raw_upper_log",
    "raw_lower_log",
    "raw_median_log",
    "range_width_pct",
    "conformal_correction",
    "target_coverage",
    "lower_quantile",
    "median_quantile",
    "upper_quantile",
    "atr_pct",
    "expected_sigma_h",
    "refit_index",
    "n_train",
    "n_validation",
)

_NUMERIC_OUTCOME_COLUMNS = (
    "horizon_bars",
    "actual_high",
    "actual_low",
    "actual_high_log",
    "actual_low_log",
    "actual_end_close",
    "upper_hit",
    "lower_hit",
    "joint_hit",
    "interval_score",
    "upper_interval_score",
    "lower_interval_score",
    "range_width_pct",
    "lower_log",
    "upper_log",
    "calibrated",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def prediction_id(
    experiment_id: str, model: str, timestamp: Any, horizon_bars: int, config_hash: str
) -> str:
    stamp = pd.Timestamp(timestamp)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    payload = f"{experiment_id}|{model}|{stamp.isoformat()}|{int(horizon_bars)}|{config_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


_BOOL_COLUMNS = ("calibrated", "upper_hit", "lower_hit", "joint_hit")


def _coerce_bool(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        return float(bool(value))
    if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
        return 1.0 if float(value) != 0.0 else 0.0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return 1.0
        if lowered in {"false", "0", "no"}:
            return 0.0
    return float("nan")


def _coerce(rows, columns, numeric, timestamps, schema) -> pd.DataFrame:
    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if frame.empty:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in columns})
    for column in columns:
        if column not in frame.columns:
            frame[column] = np.nan
    frame = frame.loc[:, list(columns)].copy()
    for column in timestamps:
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    for column in numeric:
        if column not in _BOOL_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in _BOOL_COLUMNS:
        if column in frame.columns:
            frame[column] = frame[column].map(_coerce_bool)
    for column in frame.columns:
        if column in timestamps or column in numeric or column in _BOOL_COLUMNS:
            continue
        frame[column] = frame[column].astype("string")
    frame["schema_version"] = schema
    return frame.reset_index(drop=True)


def _coerce_predictions(rows) -> pd.DataFrame:
    return _coerce(
        rows,
        PREDICTION_COLUMNS,
        _NUMERIC_PREDICTION_COLUMNS,
        ("timestamp", "forecast_end", "refit_timestamp"),
        PREDICTION_SCHEMA_VERSION,
    )


def _coerce_outcomes(rows) -> pd.DataFrame:
    return _coerce(
        rows,
        OUTCOME_COLUMNS,
        _NUMERIC_OUTCOME_COLUMNS,
        ("origin_timestamp", "outcome_timestamp", "attached_at"),
        OUTCOME_SCHEMA_VERSION,
    )


def empty_predictions() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in PREDICTION_COLUMNS})


def empty_outcomes() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in OUTCOME_COLUMNS})


def _atomic_write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(suffix=".parquet.tmp", dir=str(path.parent))
    os.close(handle)
    tmp_path = Path(tmp)
    try:
        frame.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:  # pragma: no cover - Windows lock
                pass


def _canonical(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    out = frame.loc[:, list(columns)].copy()
    for column in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[column]):
            out[column] = out[column].astype("datetime64[ns, UTC]").astype("int64")
        elif out[column].dtype == object or str(out[column].dtype).startswith("string"):
            out[column] = out[column].astype("string").fillna("")
        else:
            out[column] = pd.to_numeric(out[column], errors="coerce").fillna(np.nan)
    return out


def _content_hash(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    canonical = _canonical(frame, columns)
    hashed = pd.util.hash_pandas_object(canonical, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:24]


def read_predictions(settings: ExpectedRangeSettings, path: Optional[Path] = None) -> pd.DataFrame:
    target = Path(path) if path is not None else settings.ledger_path()
    if not target.exists():
        return empty_predictions()
    return _coerce_predictions(pd.read_parquet(target))


def read_outcomes(settings: ExpectedRangeSettings, path: Optional[Path] = None) -> pd.DataFrame:
    target = Path(path) if path is not None else settings.outcomes_path()
    if not target.exists():
        return empty_outcomes()
    return _coerce_outcomes(pd.read_parquet(target))


def join_predictions_outcomes(
    predictions: pd.DataFrame, outcomes: pd.DataFrame
) -> pd.DataFrame:
    if predictions is None or predictions.empty:
        return empty_predictions().iloc[:0].copy()
    left = predictions.copy()
    right = outcomes.copy() if outcomes is not None and not outcomes.empty else empty_outcomes()
    drop = [c for c in right.columns if c in left.columns and c != "prediction_id"]
    merged = left.merge(right.drop(columns=drop), on="prediction_id", how="left")
    return merged.sort_values(["timestamp", "horizon_bars"], kind="stable").reset_index(drop=True)


def _append(
    rows,
    settings: ExpectedRangeSettings,
    *,
    path: Path,
    columns: Sequence[str],
    coercion,
    reader,
    sort_columns: Sequence[str],
    ignore_keys: Sequence[str],
) -> Dict[str, Any]:
    target = Path(path)
    incoming = coercion(rows)
    existing = reader(settings, target)
    if incoming.empty:
        return {"written": 0, "total": int(len(existing))}
    key = "prediction_id"
    if incoming[key].duplicated().any():
        raise ValueError("incoming expected-range batch contains duplicate prediction ids")
    if not existing.empty:
        clash = set(existing[key]).intersection(incoming[key])
        if clash:
            old = existing.set_index(key).loc[sorted(clash)]
            new = incoming.set_index(key).loc[sorted(clash)]
            compare = [c for c in columns if c not in ignore_keys and c != key]
            old_hash = pd.util.hash_pandas_object(_canonical(old, compare), index=False)
            new_hash = pd.util.hash_pandas_object(_canonical(new, compare), index=False)
            if not old_hash.equals(new_hash):
                raise ValueError(
                    "refusing to overwrite an existing expected-range row with different "
                    f"content: {sorted(clash)[:5]}. The ledger is immutable."
                )
            incoming = incoming.loc[~incoming[key].isin(clash)]
    combined = pd.concat([existing, incoming], ignore_index=True)
    combined = combined.sort_values(list(sort_columns), kind="stable").reset_index(drop=True)
    _atomic_write(combined, target)
    _write_meta(settings)
    return {
        "written": int(len(incoming)),
        "total": int(len(combined)),
        "content_hash": _content_hash(combined, columns),
    }


def append_predictions(
    rows, settings: ExpectedRangeSettings, *, path: Optional[Path] = None
) -> Dict[str, Any]:
    return _append(
        rows,
        settings,
        path=path or settings.ledger_path(),
        columns=PREDICTION_COLUMNS,
        coercion=_coerce_predictions,
        reader=read_predictions,
        sort_columns=("timestamp", "horizon_bars"),
        ignore_keys=("created_at", "schema_version"),
    )


def append_outcomes(
    rows, settings: ExpectedRangeSettings, *, path: Optional[Path] = None
) -> Dict[str, Any]:
    return _append(
        rows,
        settings,
        path=path or settings.outcomes_path(),
        columns=OUTCOME_COLUMNS,
        coercion=_coerce_outcomes,
        reader=read_outcomes,
        sort_columns=("origin_timestamp", "horizon_bars"),
        ignore_keys=("attached_at", "schema_version"),
    )


def _write_meta(settings: ExpectedRangeSettings) -> Dict[str, Any]:
    predictions = read_predictions(settings)
    outcomes = read_outcomes(settings)
    meta = {
        "prediction_schema": PREDICTION_SCHEMA_VERSION,
        "outcome_schema": OUTCOME_SCHEMA_VERSION,
        "updated_at": _utc_now(),
        "predictions": {
            "rows": int(len(predictions)),
            "content_hash": _content_hash(predictions, PREDICTION_COLUMNS) if not predictions.empty else None,
        },
        "outcomes": {
            "rows": int(len(outcomes)),
            "content_hash": _content_hash(outcomes, OUTCOME_COLUMNS) if not outcomes.empty else None,
        },
    }
    for path in (settings.ledger_path(), settings.outcomes_path()):
        meta_path = path.with_suffix(path.suffix + ".meta.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp = tempfile.mkstemp(suffix=".json.tmp", dir=str(path.parent))
        os.close(handle)
        tmp_path = Path(tmp)
        try:
            tmp_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            os.replace(tmp_path, meta_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:  # pragma: no cover - Windows lock
                    pass
    return meta


def ledger_meta(settings: ExpectedRangeSettings) -> Dict[str, Any]:
    path = settings.ledger_path().with_suffix(settings.ledger_path().suffix + ".meta.json")
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
