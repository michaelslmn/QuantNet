"""Append-only prediction ledger for trend intelligence.

Why two tables
--------------
A forecast is issued at origin ``t`` and its target only becomes observable at
``t + h``.  Storing the outcome in the same row would mean editing the row later,
which destroys the audit trail: the number you see today would no longer be the
number the model produced.  Predictions and outcomes are therefore separate
Parquet tables keyed by ``prediction_id``.

Guarantees
----------
* A prediction row is never modified.  Appending re-reads the existing table and
  refuses to write a duplicate ``prediction_id`` whose payload differs.
* Outcomes are appended to their own table; a prediction whose horizon has not
  matured gets no outcome row at all.
* A model retrain creates a new ``experiment_id`` / ``model_version``; old rows
  keep pointing at the model that actually produced them.
* Writes are atomic at the process level: the new table is written to a temporary
  file in the same directory and then moved into place.

The ledger stores *knowledge*, not conclusions: probabilities are exactly what the
model returned, ``calibration_active`` says whether isotonic calibration was
applied, and ``config_hash`` identifies the settings used.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .config import TrendSettings

PREDICTION_SCHEMA_VERSION = "trend-predictions-1.0"
OUTCOME_SCHEMA_VERSION = "trend-outcomes-1.0"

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
    "current_score",
    "current_direction",
    "current_category",
    "current_label",
    "predicted_direction",
    "predicted_score",
    "predicted_category",
    "predicted_label",
    "prob_strengthening",
    "prob_weakening",
    "prob_stable",
    "prob_continuation",
    "prob_reversal",
    "prob_ranging",
    "prob_bear",
    "prob_neutral",
    "prob_bull",
    "expected_delta_score",
    "forecast_uncertainty",
    "interval_low",
    "interval_high",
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
    "hmm_regime",
    "hmm_regime_age",
    "hmm_prob_transition",
    "hmm_probabilities_json",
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
    "actual_return",
    "actual_score",
    "actual_direction",
    "actual_category",
    "actual_delta_score",
    "actual_strength_event",
    "actual_continuation",
    "actual_reversal",
    "actual_ranging",
    "actual_efficiency",
    "actual_displacement_atr",
    "actual_persistence",
    "actual_consistency",
    "abs_error",
    "sq_error",
    "direction_change_correct",
    "category_correct",
    "direction_correct",
    "strength_event_correct",
    "matured",
    "schema_version",
)

_NUMERIC_PREDICTION_COLUMNS: tuple[str, ...] = (
    "origin_index",
    "btc_price",
    "horizon_bars",
    "current_score",
    "predicted_score",
    "prob_strengthening",
    "prob_weakening",
    "prob_stable",
    "prob_continuation",
    "prob_reversal",
    "prob_ranging",
    "prob_bear",
    "prob_neutral",
    "prob_bull",
    "expected_delta_score",
    "forecast_uncertainty",
    "interval_low",
    "interval_high",
    "calibration_active",
    "refit_index",
    "n_train",
    "hmm_regime_age",
    "hmm_prob_transition",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def prediction_id(
    experiment_id: str,
    model: str,
    timestamp: Any,
    horizon_bars: int,
    config_hash: str,
) -> str:
    """Stable id for one (experiment, model, origin, horizon) forecast."""
    stamp = pd.Timestamp(timestamp)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    payload = f"{experiment_id}|{model}|{stamp.isoformat()}|{int(horizon_bars)}|{config_hash}"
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
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    for column in _NUMERIC_PREDICTION_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["origin_index"] = frame["origin_index"].astype("float64")
    frame["horizon_bars"] = frame["horizon_bars"].astype("float64")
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
    for column in ("origin_timestamp", "outcome_timestamp"):
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    numeric = [
        c
        for c in OUTCOME_COLUMNS
        if c
        not in {
            "prediction_id",
            "experiment_id",
            "model",
            "horizon_label",
            "origin_timestamp",
            "outcome_timestamp",
            "attached_at",
            "actual_direction",
            "actual_category",
            "actual_strength_event",
            "schema_version",
        }
    ]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["matured"] = frame["matured"].astype("boolean")
    frame["schema_version"] = OUTCOME_SCHEMA_VERSION
    return frame.reset_index(drop=True)


def matured_mask(frame: pd.DataFrame) -> pd.Series:
    """Boolean mask of matured rows, whatever numeric/boolean dtype was loaded.

    The outcome table stores ``matured`` as pandas' nullable ``boolean`` dtype.
    ``pd.to_numeric(...).fillna(0)`` rejects that dtype, so evaluation,
    diagnostics and the dashboard all use this one conversion instead.
    """
    if frame is None:
        return pd.Series(dtype=bool)
    if frame.empty or "matured" not in frame.columns:
        return pd.Series(False, index=frame.index, dtype=bool)
    values = frame["matured"]
    return values.fillna(False).astype(bool)


def empty_predictions() -> pd.DataFrame:
    frame = pd.DataFrame({column: pd.Series(dtype="object") for column in PREDICTION_COLUMNS})
    frame["timestamp"] = pd.Series(dtype="datetime64[ns, UTC]")
    frame["forecast_end"] = pd.Series(dtype="datetime64[ns, UTC]")
    frame["refit_timestamp"] = pd.Series(dtype="datetime64[ns, UTC]")
    return frame


def empty_outcomes() -> pd.DataFrame:
    frame = pd.DataFrame({column: pd.Series(dtype="object") for column in OUTCOME_COLUMNS})
    frame["origin_timestamp"] = pd.Series(dtype="datetime64[ns, UTC]")
    frame["outcome_timestamp"] = pd.Series(dtype="datetime64[ns, UTC]")
    return frame


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        dir=str(path.parent), prefix=f".{path.stem}-", suffix=".parquet", delete=False
    )
    handle.close()
    tmp = Path(handle.name)
    try:
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _content_hash(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    if frame.empty:
        return hashlib.sha256(b"").hexdigest()
    canonical = _canonical_frame(frame, columns)
    blob = pd.util.hash_pandas_object(canonical, index=False).to_numpy()
    return hashlib.sha256(blob.tobytes()).hexdigest()


def _canonical_frame(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Dtype-insensitive projection used to compare a stored row with a new one.

    ``read_parquet`` legitimately changes dtypes (``int64 -> float64``, ``None ->
    NaN``) without changing the information.  Comparing raw dtypes would make an
    identical duplicate look like a mutation, so values are rounded and rendered
    as text before hashing.
    """
    out = pd.DataFrame(index=frame.index)
    for column in columns:
        if column not in frame.columns:
            out[column] = ""
            continue
        series = frame[column]
        if isinstance(series.dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(
            series.dtype
        ):
            rendered = pd.to_datetime(series, utc=True, errors="coerce")
            out[column] = rendered.astype("string").fillna("")
        elif pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(
            series.dtype
        ):
            values = pd.to_numeric(series, errors="coerce").astype("float64").round(10)
            out[column] = values.map(
                lambda value: "" if pd.isna(value) else format(float(value), ".10g")
            )
        else:
            out[column] = series.astype("string").fillna("")
    return out


def read_predictions(settings: TrendSettings, path: Optional[Path] = None) -> pd.DataFrame:
    target = Path(path) if path is not None else settings.ledger_path()
    if not target.exists():
        return empty_predictions()
    frame = pd.read_parquet(target)
    return _coerce_prediction_frame(frame)


def read_outcomes(settings: TrendSettings, path: Optional[Path] = None) -> pd.DataFrame:
    target = Path(path) if path is not None else settings.outcomes_path()
    if not target.exists():
        return empty_outcomes()
    frame = pd.read_parquet(target)
    return _coerce_outcome_frame(frame)


def append_predictions(
    rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
    settings: TrendSettings,
    *,
    path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Append immutable prediction rows and return a summary of the write."""
    target = Path(path) if path is not None else settings.ledger_path()
    incoming = _coerce_prediction_frame(rows)
    if incoming.empty:
        return {"written": 0, "total": int(len(read_predictions(settings, target))), "duplicates": 0}
    if incoming["prediction_id"].duplicated().any():
        duplicated = incoming.loc[
            incoming["prediction_id"].duplicated(keep=False), "prediction_id"
        ].unique()
        raise ValueError(
            f"the incoming prediction batch contains duplicate ids: {duplicated[:5]}"
        )
    existing = read_predictions(settings, target)
    if not existing.empty:
        clash = set(existing["prediction_id"]).intersection(incoming["prediction_id"])
        if clash:
            old = existing.set_index("prediction_id").loc[sorted(clash)]
            new = incoming.set_index("prediction_id").loc[sorted(clash)]
            compare_columns = [
                c
                for c in PREDICTION_COLUMNS
                if c not in {"prediction_id", "created_at", "schema_version"}
            ]
            old_blob = pd.util.hash_pandas_object(
                _canonical_frame(old, compare_columns), index=True
            )
            new_blob = pd.util.hash_pandas_object(
                _canonical_frame(new, compare_columns), index=True
            )
            if not old_blob.equals(new_blob):
                raise ValueError(
                    "refusing to overwrite an existing prediction with different content: "
                    f"{sorted(clash)[:5]}. The ledger is immutable."
                )
            incoming = incoming.loc[~incoming["prediction_id"].isin(clash)]
    combined = pd.concat([existing, incoming], ignore_index=True)
    combined = combined.sort_values(["timestamp", "model", "horizon_bars"], kind="stable")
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
    settings: TrendSettings,
    *,
    path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Append matured outcomes.  Outcomes are immutable once written."""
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
            compare_columns = [
                c for c in OUTCOME_COLUMNS if c not in {"prediction_id", "schema_version"}
            ]
            if not pd.util.hash_pandas_object(_canonical_frame(old, compare_columns), index=True).equals(
                pd.util.hash_pandas_object(_canonical_frame(new, compare_columns), index=True)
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


def _meta_path(settings: TrendSettings, path: Path) -> Path:
    return path.with_suffix(".meta.json")


def _write_meta(settings: TrendSettings, *, path: Path) -> Dict[str, Any]:
    target = Path(path)
    predictions_path = settings.ledger_path()
    outcomes_path = settings.outcomes_path()
    if target == outcomes_path:
        # An outcome append must not read the outcome table as if it were the
        # prediction table. Both tables are read from their canonical locations.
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
            "content_hash": _content_hash(predictions, PREDICTION_COLUMNS),
            "experiments": (
                sorted(predictions["experiment_id"].dropna().unique().tolist())
                if not predictions.empty
                else []
            ),
        },
        "outcomes": {
            "rows": int(len(outcomes)),
            "path": str(outcomes_path),
            "content_hash": _content_hash(outcomes, OUTCOME_COLUMNS),
        },
        "immutability": (
            "Predictions are append-only. A duplicate prediction_id with different "
            "content is rejected; outcomes live in a separate table."
        ),
    }
    # Both canonical meta files describe the same ledger state, so refreshing one
    # also refreshes the other. Otherwise appending outcomes would leave
    # predictions.meta.json reporting zero outcomes.
    if target in (predictions_path, outcomes_path):
        meta_paths = [predictions_path, outcomes_path]
    else:
        meta_paths = [target]
    for meta_target in meta_paths:
        meta_path = _meta_path(settings, meta_target)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def ledger_meta(settings: TrendSettings) -> Dict[str, Any]:
    path = _meta_path(settings, settings.ledger_path())
    if not path.exists():
        predictions = read_predictions(settings)
        return {
            "predictions": {"rows": int(len(predictions))},
            "outcomes": {"rows": int(len(read_outcomes(settings)))},
            "updated_at": None,
        }
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"predictions": {"rows": 0}, "outcomes": {"rows": 0}, "note": "meta unreadable"}


def join_predictions_outcomes(
    predictions: pd.DataFrame, outcomes: pd.DataFrame
) -> pd.DataFrame:
    """Read-only join.  Never written back to either table."""
    if predictions.empty:
        return predictions.copy()
    if outcomes.empty:
        joined = predictions.copy()
        for column in OUTCOME_COLUMNS:
            if column not in joined.columns and column != "prediction_id":
                joined[column] = pd.NA
        return joined
    return predictions.merge(outcomes, on="prediction_id", how="left", suffixes=("", "_outcome"))


def latest_predictions(
    settings: TrendSettings,
    *,
    model: Optional[str] = None,
    horizon: Optional[str] = None,
) -> pd.DataFrame:
    frame = read_predictions(settings)
    if frame.empty:
        return frame
    if model:
        frame = frame.loc[frame["model"] == model]
    if horizon:
        frame = frame.loc[frame["horizon_label"] == horizon]
    if frame.empty:
        return frame
    return frame.sort_values("timestamp").groupby(
        ["model", "horizon_label"], as_index=False, sort=False
    ).tail(1)
