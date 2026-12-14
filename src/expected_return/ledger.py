"""Append-only forecast and outcome ledgers for expected returns.

A forecast is issued at origin ``t`` for a target observed at ``t + h``.  The
outcome is stored in a separate table so a written forecast is never edited:
what the page shows for a past origin is exactly what the model produced then.

Guarantees
----------
* Prediction rows are immutable.  Re-appending an identical row is a no-op; a
  conflicting payload for the same ``prediction_id`` raises.
* Outcomes only exist for matured horizons and are immutable once written.
* A retrain gets a new ``experiment_id`` / ``model_version``; old rows keep the
  provenance of the model that actually produced them.
* Writes are atomic: the combined table is written to a temporary file in the
  same directory and moved into place.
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

from .config import ExpectedReturnSettings

PREDICTION_SCHEMA_VERSION = "expected-return-predictions-1.0"
OUTCOME_SCHEMA_VERSION = "expected-return-outcomes-1.0"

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
    "predicted_log_return",
    "predicted_simple_return",
    "predicted_direction",
    "prob_down",
    "prob_neutral",
    "prob_up",
    "forecast_uncertainty",
    "interval_low",
    "interval_high",
    "pred_q10",
    "pred_q50",
    "pred_q90",
    "sigma_method",
    "model",
    "model_version",
    "feature_set",
    "config_hash",
    "refit_timestamp",
    "refit_index",
    "train_start",
    "train_end",
    "n_train",
    "n_validation",
    "hmm_regime",
    "hmm_regime_age",
    "hmm_prob_transition",
    "hmm_probabilities_json",
    "market_regime",
    "vol_regime",
    "neutral_band_bps",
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
    "actual_price",
    "actual_log_return",
    "actual_simple_return",
    "actual_direction",
    "abs_error",
    "sq_error",
    "direction_correct",
    "interval_hit",
    "matured",
    "schema_version",
)

_NUMERIC_PREDICTION_COLUMNS: tuple[str, ...] = (
    "origin_index",
    "btc_price",
    "horizon_bars",
    "predicted_log_return",
    "predicted_simple_return",
    "prob_down",
    "prob_neutral",
    "prob_up",
    "forecast_uncertainty",
    "interval_low",
    "interval_high",
    "pred_q10",
    "pred_q50",
    "pred_q90",
    "refit_index",
    "n_train",
    "n_validation",
    "hmm_regime_age",
    "hmm_prob_transition",
    "neutral_band_bps",
)

_NUMERIC_OUTCOME_COLUMNS: tuple[str, ...] = (
    "horizon_bars",
    "actual_price",
    "actual_log_return",
    "actual_simple_return",
    "abs_error",
    "sq_error",
    "direction_correct",
    "interval_hit",
    "matured",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def prediction_id(
    experiment_id: str, model: str, timestamp: Any, horizon_bars: int, config_hash: str
) -> str:
    stamp = pd.Timestamp(timestamp)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    payload = (
        f"{experiment_id}|{model}|{stamp.isoformat()}|{int(horizon_bars)}|{config_hash}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _coerce_prediction_frame(
    rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
) -> pd.DataFrame:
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
    frame["origin_index"] = frame["origin_index"].astype("float64")
    frame["horizon_bars"] = frame["horizon_bars"].astype("float64")
    frame["n_train"] = frame["n_train"].astype("float64")
    frame["n_validation"] = frame["n_validation"].astype("float64")
    for column in frame.columns.difference(
        ["timestamp", "forecast_end", "refit_timestamp"]
    ):
        if frame[column].dtype == object:
            frame[column] = frame[column].astype("string")
    frame["schema_version"] = PREDICTION_SCHEMA_VERSION
    return frame.reset_index(drop=True)


def _coerce_outcome_frame(
    rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
) -> pd.DataFrame:
    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if frame.empty:
        return empty_outcomes()
    for column in OUTCOME_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    frame = frame.loc[:, list(OUTCOME_COLUMNS)].copy()
    for column in ("origin_timestamp", "outcome_timestamp", "attached_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    for column in _NUMERIC_OUTCOME_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["horizon_bars"] = frame["horizon_bars"].astype("float64")
    for column in frame.columns.difference(
        ["origin_timestamp", "outcome_timestamp", "attached_at"]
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
        if pd.api.types.is_datetime64_any_dtype(out[column]):
            out[column] = out[column].astype("datetime64[ns, UTC]").astype("int64")
        elif out[column].dtype == object or str(out[column].dtype).startswith("string"):
            out[column] = out[column].astype("string").fillna("")
        else:
            out[column] = pd.to_numeric(out[column], errors="coerce").fillna(np.nan)
    return out


def _content_hash(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    canonical = _canonical_frame(frame, columns)
    hashed = pd.util.hash_pandas_object(canonical, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:24]


def read_predictions(
    settings: ExpectedReturnSettings, path: Optional[Path] = None
) -> pd.DataFrame:
    target = Path(path) if path is not None else settings.ledger_path()
    if not target.exists():
        return empty_predictions()
    return _coerce_prediction_frame(pd.read_parquet(target))


def read_outcomes(
    settings: ExpectedReturnSettings, path: Optional[Path] = None
) -> pd.DataFrame:
    target = Path(path) if path is not None else settings.outcomes_path()
    if not target.exists():
        return empty_outcomes()
    return _coerce_outcome_frame(pd.read_parquet(target))


def append_predictions(
    rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
    settings: ExpectedReturnSettings,
    *,
    path: Optional[Path] = None,
) -> Dict[str, Any]:
    target = Path(path) if path is not None else settings.ledger_path()
    incoming = _coerce_prediction_frame(rows)
    if incoming.empty:
        return {
            "written": 0,
            "total": int(len(read_predictions(settings, target))),
            "duplicates": 0,
        }
    if incoming["prediction_id"].duplicated().any():
        duplicated = incoming.loc[
            incoming["prediction_id"].duplicated(keep=False), "prediction_id"
        ].unique()
        raise ValueError(
            f"the incoming prediction batch contains duplicate ids: {list(duplicated[:5])}"
        )
    existing = read_predictions(settings, target)
    if not existing.empty:
        clash = set(existing["prediction_id"]).intersection(incoming["prediction_id"])
        if clash:
            old = existing.set_index("prediction_id").loc[sorted(clash)]
            new = incoming.set_index("prediction_id").loc[sorted(clash)]
            compare = [
                c
                for c in PREDICTION_COLUMNS
                if c not in {"prediction_id", "created_at", "schema_version"}
            ]
            if not pd.util.hash_pandas_object(
                _canonical_frame(old, compare), index=True
            ).equals(
                pd.util.hash_pandas_object(_canonical_frame(new, compare), index=True)
            ):
                raise ValueError(
                    "refusing to overwrite an existing forecast with different content: "
                    f"{sorted(clash)[:5]}. The ledger is immutable."
                )
            incoming = incoming.loc[~incoming["prediction_id"].isin(clash)]
    combined = pd.concat([existing, incoming], ignore_index=True)
    combined = combined.sort_values(
        ["timestamp", "model", "horizon_bars"], kind="stable"
    )
    _atomic_parquet(combined.reset_index(drop=True), target)
    _write_meta(settings, path=target)
    return {
        "written": int(len(incoming)),
        "total": int(len(combined)),
        "duplicates": int(len(rows) - len(incoming)) if not isinstance(rows, pd.DataFrame) else int(len(rows) - len(incoming)),
        "content_hash": _content_hash(combined, PREDICTION_COLUMNS),
    }


def append_outcomes(
    rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
    settings: ExpectedReturnSettings,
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
            old = existing.set_index("prediction_id").loc[sorted(clash)]
            new = incoming.set_index("prediction_id").loc[sorted(clash)]
            compare = [
                c for c in OUTCOME_COLUMNS if c not in {"prediction_id", "schema_version"}
            ]
            if not pd.util.hash_pandas_object(
                _canonical_frame(old, compare), index=True
            ).equals(
                pd.util.hash_pandas_object(_canonical_frame(new, compare), index=True)
            ):
                raise ValueError(
                    "refusing to overwrite an existing outcome: "
                    f"{sorted(clash)[:5]}. Outcomes are immutable."
                )
            incoming = incoming.loc[~incoming["prediction_id"].isin(clash)]
    combined = pd.concat([existing, incoming], ignore_index=True)
    combined = combined.sort_values(
        ["origin_timestamp", "model", "horizon_bars"], kind="stable"
    )
    _atomic_parquet(combined.reset_index(drop=True), target)
    _write_meta(settings, path=target)
    return {"written": int(len(incoming)), "total": int(len(combined))}


def _write_meta(
    settings: ExpectedReturnSettings, *, path: Path
) -> Dict[str, Any]:
    target = Path(path)
    predictions_path = settings.ledger_path()
    outcomes_path = settings.outcomes_path()
    if target == outcomes_path:
        predictions = read_predictions(settings)
        outcomes = read_outcomes(settings, target)
    else:
        predictions = read_predictions(settings, target)
        outcomes = read_outcomes(settings)
        predictions_path = target
    meta = {
        "prediction_schema": PREDICTION_SCHEMA_VERSION,
        "outcome_schema": OUTCOME_SCHEMA_VERSION,
        "updated_at": _utc_now(),
        "predictions": {
            "rows": int(len(predictions)),
            "path": str(predictions_path),
            "content_hash": (
                _content_hash(predictions, PREDICTION_COLUMNS)
                if not predictions.empty
                else None
            ),
        },
        "outcomes": {
            "rows": int(len(outcomes)),
            "path": str(outcomes_path),
            "content_hash": (
                _content_hash(outcomes, OUTCOME_COLUMNS)
                if not outcomes.empty
                else None
            ),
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


def ledger_meta(settings: ExpectedReturnSettings) -> Dict[str, Any]:
    meta_path = settings.ledger_path().with_suffix(
        settings.ledger_path().suffix + ".meta.json"
    )
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def join_predictions_outcomes(
    predictions: pd.DataFrame, outcomes: pd.DataFrame
) -> pd.DataFrame:
    """Left-join outcomes onto predictions, keeping immature forecasts."""
    if predictions is None or predictions.empty:
        return pd.DataFrame()
    if outcomes is None or outcomes.empty:
        joined = predictions.copy()
        for column in ("actual_log_return", "actual_simple_return", "actual_direction"):
            joined[column] = np.nan
        joined["matured"] = False
        return joined
    joined = predictions.merge(
        outcomes,
        on="prediction_id",
        how="left",
        suffixes=("", "_outcome"),
    )
    if "matured" not in joined.columns:
        joined["matured"] = joined["actual_log_return"].notna()
    else:
        joined["matured"] = joined["matured"].fillna(False).astype(bool)
    return joined
