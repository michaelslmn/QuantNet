"""Append-only prediction and outcome ledgers for reversal probabilities.

A prediction is issued at origin ``t`` for a forward horizon.  Its outcome is
stored separately so the written forecast is never edited.  Every row carries
its model id, calibration state, feature snapshot and provenance, making the
history replayable.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .config import TrendReversalSettings

PREDICTION_SCHEMA_VERSION = "trend-reversal-predictions-1.0"
OUTCOME_SCHEMA_VERSION = "trend-reversal-outcomes-1.0"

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
    "trend",
    "expected_direction",
    "stage",
    "risk_class",
    "prob_continuation",
    "prob_to_bullish",
    "prob_to_bearish",
    "prob_reversal",
    "prob_target",
    "prob_bullish_to_bearish",
    "prob_bearish_to_bullish",
    "prob_sideways_to_bullish",
    "prob_sideways_to_bearish",
    "model_confidence",
    "trend_strength",
    "model",
    "model_version",
    "feature_set",
    "config_hash",
    "calibration_active",
    "refit_timestamp",
    "refit_index",
    "train_start",
    "train_end",
    "n_train",
    "n_validation",
    "feature_snapshot_json",
    "schema_version",
)

OUTCOME_COLUMNS: tuple[str, ...] = (
    "prediction_id",
    "experiment_id",
    "model",
    "horizon_label",
    "horizon_bars",
    "origin_timestamp",
    "outcome_timestamp",
    "attached_at",
    "actual_outcome",
    "actual_direction",
    "event_id",
    "confirmation_timestamp",
    "confirmation_lag_bars",
    "warning",
    "warning_correct",
    "matured",
    "schema_version",
)

_NUMERIC_PREDICTION_COLUMNS: tuple[str, ...] = (
    "origin_index",
    "btc_price",
    "horizon_bars",
    "prob_continuation",
    "prob_to_bullish",
    "prob_to_bearish",
    "prob_reversal",
    "prob_target",
    "prob_bullish_to_bearish",
    "prob_bearish_to_bullish",
    "prob_sideways_to_bullish",
    "prob_sideways_to_bearish",
    "model_confidence",
    "trend_strength",
    "refit_index",
    "n_train",
    "n_validation",
)

_NUMERIC_OUTCOME_COLUMNS: tuple[str, ...] = (
    "horizon_bars",
    "confirmation_lag_bars",
    "warning",
    "warning_correct",
    "matured",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def prediction_id(
    experiment_id: str,
    model: str,
    timestamp: Any,
    horizon_bars: int,
    trend: str,
    config_hash: str,
) -> str:
    stamp = pd.Timestamp(timestamp)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    payload = (
        f"{experiment_id}|{model}|{stamp.isoformat()}|{int(horizon_bars)}|{trend}|{config_hash}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _coerce_prediction_frame(rows: Sequence[Mapping[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if frame.empty:
        return empty_predictions()
    for column in PREDICTION_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    frame = frame.loc[:, list(PREDICTION_COLUMNS)].copy()
    for column in ("timestamp", "forecast_end", "refit_timestamp"):
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    for column in _NUMERIC_PREDICTION_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in frame.columns.difference(["timestamp", "forecast_end", "refit_timestamp"]):
        if frame[column].dtype == object:
            frame[column] = frame[column].astype("string")
    frame["schema_version"] = PREDICTION_SCHEMA_VERSION
    return frame.reset_index(drop=True)


def _coerce_outcome_frame(rows: Sequence[Mapping[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if frame.empty:
        return empty_outcomes()
    for column in OUTCOME_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    frame = frame.loc[:, list(OUTCOME_COLUMNS)].copy()
    for column in ("origin_timestamp", "outcome_timestamp", "confirmation_timestamp", "attached_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    for column in _NUMERIC_OUTCOME_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in frame.columns.difference(
        ["origin_timestamp", "outcome_timestamp", "confirmation_timestamp", "attached_at"]
    ):
        if frame[column].dtype == object:
            frame[column] = frame[column].astype("string")
    frame["schema_version"] = OUTCOME_SCHEMA_VERSION
    return frame.reset_index(drop=True)


def empty_predictions() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in PREDICTION_COLUMNS})


def empty_outcomes() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in OUTCOME_COLUMNS})


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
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


def _canonical_frame(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    out = frame.loc[:, list(columns)].copy()
    for column in out.columns:
        dtype = out[column].dtype
        if pd.api.types.is_datetime64_any_dtype(dtype):
            out[column] = out[column].astype("datetime64[ns, UTC]").astype("int64")
        elif pd.api.types.is_numeric_dtype(dtype):
            out[column] = pd.to_numeric(out[column], errors="coerce").fillna(np.nan)
        else:
            # Pandas 3 exposes text columns with a ``str`` dtype, which older
            # ``startswith("string")`` checks miss.  Treat every non-numeric,
            # non-datetime column as text so a changed label changes the hash.
            out[column] = out[column].astype("string").fillna("")
    return out


def _content_hash(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    canonical = _canonical_frame(frame, columns)
    hashed = pd.util.hash_pandas_object(canonical, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:24]


def read_predictions(settings: TrendReversalSettings, path: Optional[Path] = None) -> pd.DataFrame:
    target = Path(path) if path is not None else settings.ledger_path()
    if not target.exists():
        return empty_predictions()
    return _coerce_prediction_frame(pd.read_parquet(target))


def read_outcomes(settings: TrendReversalSettings, path: Optional[Path] = None) -> pd.DataFrame:
    target = Path(path) if path is not None else settings.outcomes_path()
    if not target.exists():
        return empty_outcomes()
    return _coerce_outcome_frame(pd.read_parquet(target))


def append_predictions(
    rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
    settings: TrendReversalSettings,
    *,
    path: Optional[Path] = None,
) -> Dict[str, Any]:
    target = Path(path) if path is not None else settings.ledger_path()
    incoming = _coerce_prediction_frame(rows)
    if incoming.empty:
        return {"written": 0, "total": int(len(read_predictions(settings, target)))}
    if incoming["prediction_id"].duplicated().any():
        ids = incoming.loc[incoming["prediction_id"].duplicated(keep=False), "prediction_id"].unique()
        raise ValueError(f"the incoming prediction batch contains duplicate ids: {list(ids[:5])}")
    existing = read_predictions(settings, target)
    if not existing.empty:
        clash = set(existing["prediction_id"]).intersection(incoming["prediction_id"])
        if clash:
            compare = [
                c for c in PREDICTION_COLUMNS
                if c not in {"prediction_id", "created_at", "schema_version"}
            ]
            old = existing.set_index("prediction_id").loc[sorted(clash)]
            new = incoming.set_index("prediction_id").loc[sorted(clash)]
            if not pd.util.hash_pandas_object(_canonical_frame(old, compare), index=True).equals(
                pd.util.hash_pandas_object(_canonical_frame(new, compare), index=True)
            ):
                raise ValueError(
                    "refusing to overwrite an existing forecast with different content: "
                    f"{sorted(clash)[:5]}. The ledger is immutable."
                )
            incoming = incoming.loc[~incoming["prediction_id"].isin(clash)]
    combined = pd.concat([existing, incoming], ignore_index=True)
    combined = combined.sort_values(["timestamp", "model", "horizon_bars", "trend"], kind="stable")
    _atomic_parquet(combined.reset_index(drop=True), target)
    _write_meta(settings, path=target)
    return {
        "written": int(len(incoming)),
        "total": int(len(combined)),
        "content_hash": _content_hash(combined, PREDICTION_COLUMNS),
    }


def append_outcomes(
    rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
    settings: TrendReversalSettings,
    *,
    path: Optional[Path] = None,
) -> Dict[str, Any]:
    target = Path(path) if path is not None else settings.outcomes_path()
    incoming = _coerce_outcome_frame(rows)
    if incoming.empty:
        return {"written": 0, "total": int(len(read_outcomes(settings, target)))}
    if incoming["prediction_id"].duplicated().any():
        raise ValueError("the incoming outcome batch contains duplicate prediction ids")
    existing = read_outcomes(settings, target)
    if not existing.empty:
        clash = set(existing["prediction_id"]).intersection(incoming["prediction_id"])
        if clash:
            compare = [c for c in OUTCOME_COLUMNS if c not in {"prediction_id", "schema_version"}]
            old = existing.set_index("prediction_id").loc[sorted(clash)]
            new = incoming.set_index("prediction_id").loc[sorted(clash)]
            if not pd.util.hash_pandas_object(_canonical_frame(old, compare), index=True).equals(
                pd.util.hash_pandas_object(_canonical_frame(new, compare), index=True)
            ):
                raise ValueError(
                    "refusing to overwrite an existing outcome: "
                    f"{sorted(clash)[:5]}. Outcomes are immutable."
                )
            incoming = incoming.loc[~incoming["prediction_id"].isin(clash)]
    combined = pd.concat([existing, incoming], ignore_index=True)
    combined = combined.sort_values(["origin_timestamp", "model", "horizon_bars"], kind="stable")
    _atomic_parquet(combined.reset_index(drop=True), target)
    _write_meta(settings, path=target)
    return {"written": int(len(incoming)), "total": int(len(combined))}


def _write_meta(settings: TrendReversalSettings, *, path: Path) -> Dict[str, Any]:
    target = Path(path)
    if target == settings.outcomes_path():
        predictions = read_predictions(settings)
        outcomes = read_outcomes(settings, target)
    else:
        predictions = read_predictions(settings, target)
        outcomes = read_outcomes(settings)
    meta = {
        "prediction_schema": PREDICTION_SCHEMA_VERSION,
        "outcome_schema": OUTCOME_SCHEMA_VERSION,
        "updated_at": _utc_now(),
        "predictions": {
            "rows": int(len(predictions)),
            "path": str(settings.ledger_path()),
            "content_hash": _content_hash(predictions, PREDICTION_COLUMNS) if not predictions.empty else None,
        },
        "outcomes": {
            "rows": int(len(outcomes)),
            "path": str(settings.outcomes_path()),
            "content_hash": _content_hash(outcomes, OUTCOME_COLUMNS) if not outcomes.empty else None,
        },
    }
    meta_path = target.with_suffix(target.suffix + ".meta.json")
    handle, tmp = tempfile.mkstemp(suffix=".json.tmp", dir=str(target.parent))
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


def ledger_meta(settings: TrendReversalSettings) -> Dict[str, Any]:
    path = settings.ledger_path().with_suffix(settings.ledger_path().suffix + ".meta.json")
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def join_predictions_outcomes(
    predictions: pd.DataFrame, outcomes: pd.DataFrame
) -> pd.DataFrame:
    if predictions is None or predictions.empty:
        return pd.DataFrame()
    if outcomes is None or outcomes.empty:
        joined = predictions.copy()
        for column in ("actual_outcome", "actual_direction", "event_id"):
            joined[column] = np.nan
        joined["matured"] = False
        return joined
    joined = predictions.merge(outcomes, on="prediction_id", how="left", suffixes=("", "_outcome"))
    if "matured" not in joined.columns:
        joined["matured"] = joined["actual_outcome"].notna()
    else:
        joined["matured"] = joined["matured"].fillna(False).astype(bool)
    return joined


def latest_predictions(
    settings: TrendReversalSettings,
    *,
    model: Optional[str] = None,
    horizon: Optional[str] = None,
) -> pd.DataFrame:
    frame = read_predictions(settings)
    if frame.empty:
        return frame
    if model is not None:
        frame = frame[frame["model"].astype(str) == str(model)]
    if horizon is not None:
        frame = frame[frame["horizon_label"].astype(str) == str(horizon)]
    if frame.empty:
        return frame
    return frame.loc[frame["timestamp"].idxmax()].to_frame().T


__all__ = [
    "OUTCOME_COLUMNS",
    "OUTCOME_SCHEMA_VERSION",
    "PREDICTION_COLUMNS",
    "PREDICTION_SCHEMA_VERSION",
    "append_outcomes",
    "append_predictions",
    "empty_outcomes",
    "empty_predictions",
    "join_predictions_outcomes",
    "latest_predictions",
    "ledger_meta",
    "prediction_id",
    "read_outcomes",
    "read_predictions",
]
