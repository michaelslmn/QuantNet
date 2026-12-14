"""Append-only forecast ledger and matured-outcome store.

The ledger is the reason historical analysis can be honest.  A forecast row is
written when it is issued, before its target is observable.  A later outcome is
written to a **separate** table keyed by ``forecast_id``; the original forecast is
never edited.  If a model is retrained, the new forecast gets a new
``experiment_id`` / ``model_version`` and the old rows stay exactly as they were.

Storage
-------
* ``ledger.parquet``       -- immutable forecast rows (one per model/origin/horizon);
* ``evaluations.parquet``  -- matured outcomes and row-level losses;
* ``ledger.meta.json``     -- schema version, row counts, last update.

Parquet is used because it preserves dtypes and timestamps; the experiment
directory additionally gets CSV exports for human inspection.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

SCHEMA_VERSION = "2.0"

FORECAST_COLUMNS: List[str] = [
    "experiment_id",
    "forecast_id",
    "symbol",
    "timeframe",
    "dataset_hash",
    "config_hash",
    "model_id",
    "model_version",
    "model_label",
    "origin_timestamp",
    "data_cutoff_timestamp",
    "horizon_label",
    "horizon_bars",
    "forecast_variance",
    "forecast_volatility",
    "forecast_volatility_annualized",
    "per_bar_variance",
    "units_variance",
    "units_volatility",
    "annualization_bars",
    "train_start",
    "train_end",
    "fit_timestamp",
    "n_train",
    "regime_label",
    "regime_age",
    "regime_entropy",
    "regime_probabilities",
    # Additive spec fields (v2). Old rows remain readable; missing values are NaN/empty.
    "target_kind",
    "p_up",
    "p_down",
    "p_flat",
    "predicted_direction",
    "direction_confidence",
    "vol_regime_class",
    "vol_regime_probs_json",
    "p_spike",
    "spike_threshold",
    "spike_label",
    "p_contraction",
    "contraction_threshold",
    "contraction_label",
    "forecast_variance_low",
    "forecast_variance_high",
    "forecast_vol_low",
    "forecast_vol_high",
    "uncertainty_method",
    "realized_estimator",
    "forecast_generation_timestamp",
    "status",
    "forecast_clipped",
    "message",
]

EVALUATION_COLUMNS: List[str] = [
    "forecast_id",
    "experiment_id",
    "evaluation_timestamp",
    "outcome_status",
    "realized_variance",
    "realized_volatility",
    "realized_volatility_annualized",
    "realized_mean_variance",
    "outcome_start",
    "outcome_end",
    "qlike_loss",
    "abs_error_vol",
    "sq_error_vol",
    "error_vol",
    # Additive spec fields (v2).
    "realized_direction",
    "direction_correct",
    "realized_vol_regime_class",
    "regime_correct",
    "realized_spike",
    "spike_correct",
    "realized_contraction",
    "contraction_correct",
    "realized_rv_bipower",
    "realized_rv_parkinson",
    "realized_rv_garman_klass",
    "realized_rv_rogers_satchell",
    "realized_quarticity",
    "evaluation_notes",
]


def make_forecast_id(
    experiment_id: str,
    model_id: str,
    model_version: str,
    origin_timestamp: Any,
    horizon_bars: int,
    config_hash: str,
) -> str:
    payload = "|".join(
        [
            str(experiment_id),
            str(model_id),
            str(model_version),
            str(origin_timestamp),
            str(int(horizon_bars)),
            str(config_hash),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def experiment_id(config_hash: str, dataset_hash: str, generated_at: datetime) -> str:
    stamp = generated_at.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"vf_{stamp}_{str(config_hash)[:8]}_{str(dataset_hash)[:8]}"


def _atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _read_parquet(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=list(columns))
    try:
        frame = pd.read_parquet(path)
    except Exception:
        return pd.DataFrame(columns=list(columns))
    for column in columns:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame.loc[:, list(columns)]


def load_forecasts(path: Path) -> pd.DataFrame:
    return _read_parquet(Path(path), FORECAST_COLUMNS)


def load_evaluations(path: Path) -> pd.DataFrame:
    return _read_parquet(Path(path), EVALUATION_COLUMNS)


def _sort_key(frame: pd.DataFrame) -> pd.DataFrame:
    if "origin_timestamp" in frame.columns:
        frame = frame.copy()
        frame["origin_timestamp"] = pd.to_datetime(frame["origin_timestamp"], utc=True, errors="coerce")
        frame = frame.sort_values(["origin_timestamp", "model_id", "horizon_bars"], kind="mergesort")
    return frame.reset_index(drop=True)


def _ensure_columns(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        if column not in out.columns:
            out[column] = np.nan
    return out.loc[:, list(columns)]


def append_forecasts(
    path: Path,
    frame: pd.DataFrame,
    *,
    overwrite_experiment: Optional[str] = None,
) -> Dict[str, Any]:
    """Append forecast rows without ever replacing a different experiment's history.

    ``overwrite_experiment`` is the explicit user action required to replace one
    experiment's own rows (e.g. a failed run that produced partial output).  It is
    never inferred from a matching config hash.
    """
    if frame is None or frame.empty:
        return {"written": 0, "n_rows": len(load_forecasts(path)), "replaced": 0}
    incoming = _ensure_columns(frame, FORECAST_COLUMNS)
    incoming["origin_timestamp"] = pd.to_datetime(incoming["origin_timestamp"], utc=True)
    existing = load_forecasts(path)
    existing = _ensure_columns(existing, FORECAST_COLUMNS)
    replaced = 0
    if overwrite_experiment and not existing.empty:
        mask = existing["experiment_id"] == str(overwrite_experiment)
        replaced = int(mask.sum())
        existing = existing.loc[~mask]
    combined = pd.concat([existing, incoming], ignore_index=True)
    before = len(combined)
    combined = combined.drop_duplicates(subset=["forecast_id"], keep="first")
    written = int(len(combined) - len(existing))
    combined = _sort_key(combined)
    _atomic_write_parquet(combined, Path(path))
    _write_meta(Path(path), n_forecasts=len(combined), n_evaluations=None)
    return {
        "written": written,
        "duplicates_ignored": int(before - len(combined)),
        "n_rows": int(len(combined)),
        "replaced": replaced,
    }


def append_evaluations(path: Path, frame: pd.DataFrame) -> Dict[str, Any]:
    if frame is None or frame.empty:
        return {"written": 0, "n_rows": len(load_evaluations(path))}
    incoming = _ensure_columns(frame, EVALUATION_COLUMNS)
    existing = load_evaluations(path)
    existing = _ensure_columns(existing, EVALUATION_COLUMNS)
    combined = pd.concat([existing, incoming], ignore_index=True)
    before = len(combined)
    # One matured outcome per forecast.  Existing rows win: a second evaluation
    # cannot rewrite a score that was already recorded.
    combined = combined.drop_duplicates(subset=["forecast_id"], keep="first")
    written = int(len(combined) - len(existing))
    combined = combined.sort_values("evaluation_timestamp", kind="mergesort").reset_index(drop=True)
    _atomic_write_parquet(combined, Path(path))
    _write_meta(Path(path), n_forecasts=None, n_evaluations=len(combined))
    return {
        "written": written,
        "duplicates_ignored": int(before - len(combined)),
        "n_rows": int(len(combined)),
    }


def _write_meta(path: Path, *, n_forecasts: Optional[int], n_evaluations: Optional[int]) -> None:
    meta_path = Path(path).with_name("ledger.meta.json")
    meta: Dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    meta.update(
        {
            "schema_version": SCHEMA_VERSION,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    if n_forecasts is not None:
        meta["n_forecasts"] = int(n_forecasts)
    if n_evaluations is not None:
        meta["n_evaluations"] = int(n_evaluations)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def dataset_hash(ohlcv: pd.DataFrame) -> str:
    """Stable hash of the data identity: timestamps + closes, not the file path."""
    if ohlcv is None or ohlcv.empty:
        return "empty"
    values = np.asarray(ohlcv["close"].to_numpy(dtype="float64"), dtype="float64")
    stamps = ohlcv.index.asi8
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(stamps).tobytes())
    digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()
