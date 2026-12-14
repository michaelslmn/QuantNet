"""Serialised final-segment models for predict-only ledger refreshes.

Why a bundle
------------
A walk-forward run fits models at several chronological refit origins.  The
ledger records the forecasts those fits produced, but not the fitted objects
themselves.  That means the only way to extend the ledger has been to refit
everything, which costs minutes and makes a routine candle update feel broken.

The bundle stores the **last** segment's fitted models plus the frozen category
thresholds, the data window and the provenance needed to reproduce the feature
matrix.  A refresh can then score bars that arrived after the run without
refitting and without touching any row that already exists.

What it is not
--------------
* It is not a second source of truth.  Predictions and outcomes still live only
  in the append-only ledger written by :mod:`src.trend_intelligence.ledger`.
* It is not a way to use future data: the stored models were fitted on rows that
  ended before their own forecast origins, and a refresh only appends rows whose
  timestamps are later than the last ledger origin.
* It is a derived cache.  Deleting it costs a full walk-forward, nothing more.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from .config import TrendSettings

BUNDLE_SCHEMA = "trend-bundle-1.0"
BUNDLE_SUBDIR = "bundles"
BUNDLE_SUFFIX = ".pkl"
MANIFEST_SUFFIX = ".manifest.json"


class TrendBundleError(RuntimeError):
    """The bundle is missing, unreadable or incompatible with the requested run."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def frame_fingerprint(frame: pd.DataFrame) -> str:
    """Stable hash of the OHLCV rows (values and index) used by a run.

    Appending candles must not change the overlapping rows, so a refresh can use
    this to prove that it is extending the same dataset rather than a different
    file that happens to share a start date.
    """
    columns = [
        column
        for column in ("open", "high", "low", "close", "volume")
        if column in frame.columns
    ]
    if not columns:
        return ""
    canonical = frame.loc[:, columns].astype("float64")
    hashed = pd.util.hash_pandas_object(canonical, index=True).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:32]


def bundles_dir(settings: TrendSettings) -> Path:
    return settings.artifacts_dir / BUNDLE_SUBDIR


def bundle_path(settings: TrendSettings, experiment_id: str) -> Path:
    return bundles_dir(settings) / f"{experiment_id}{BUNDLE_SUFFIX}"


def manifest_path(settings: TrendSettings, experiment_id: str) -> Path:
    return bundles_dir(settings) / f"{experiment_id}{MANIFEST_SUFFIX}"


def bundle_exists(settings: TrendSettings, experiment_id: str) -> bool:
    return bundle_path(settings, experiment_id).exists()


def save_bundle(
    settings: TrendSettings,
    experiment_id: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Persist ``payload`` atomically and return its manifest.

    The pickle holds live model objects and is written to a temporary file in
    the same directory before being moved into place.  A crash therefore leaves
    either the old bundle or the new one, never a half-written model.
    """
    directory = bundles_dir(settings)
    directory.mkdir(parents=True, exist_ok=True)
    target = bundle_path(settings, experiment_id)
    temporary = target.with_suffix(target.suffix + ".tmp")

    blob = {
        "schema": BUNDLE_SCHEMA,
        "experiment_id": str(experiment_id),
        "saved_at": _utc_now(),
        **payload,
    }
    with open(temporary, "wb") as handle:
        pickle.dump(blob, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, target)

    manifest = {
        "schema": BUNDLE_SCHEMA,
        "experiment_id": str(experiment_id),
        "saved_at": blob["saved_at"],
        "config_hash": payload.get("config_hash"),
        "data_start": payload.get("data_start"),
        "data_end": payload.get("data_end"),
        "data_fingerprint": payload.get("data_fingerprint"),
        "thresholds": payload.get("thresholds"),
        "last_fit_origin": payload.get("last_fit_origin"),
        "last_fit_timestamp": payload.get("last_fit_timestamp"),
        "active_models": list(payload.get("active_models") or []),
        "horizons": list((payload.get("settings").horizon_bars or {}).items())
        if payload.get("settings") is not None
        else [],
        "bundle_bytes": int(target.stat().st_size),
        "path": str(target),
    }
    manifest_target = manifest_path(settings, experiment_id)
    manifest_temporary = manifest_target.with_suffix(manifest_target.suffix + ".tmp")
    manifest_temporary.write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    os.replace(manifest_temporary, manifest_target)
    return manifest


def load_bundle(
    settings: TrendSettings, experiment_id: Optional[str] = None
) -> Dict[str, Any]:
    """Load a bundle, defaulting to the newest one on disk."""
    if not experiment_id:
        experiment_id = latest_bundle_experiment(settings)
    if not experiment_id:
        raise TrendBundleError(
            "no saved model bundle exists; run a walk-forward evaluation first"
        )
    target = bundle_path(settings, experiment_id)
    if not target.exists():
        raise TrendBundleError(
            f"no saved model bundle for experiment {experiment_id!r} at {target}; "
            "run a walk-forward to create one"
        )
    try:
        with open(target, "rb") as handle:
            blob = pickle.load(handle)
    except Exception as exc:  # noqa: BLE001 - corrupt cache is reported, not hidden
        raise TrendBundleError(
            f"could not read the model bundle at {target}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(blob, dict) or blob.get("schema") != BUNDLE_SCHEMA:
        raise TrendBundleError(
            f"the bundle at {target} has an unsupported schema; rerun the walk-forward"
        )
    return blob


def list_bundles(settings: TrendSettings) -> Dict[str, Dict[str, Any]]:
    """Return ``{experiment_id: manifest}`` for every readable manifest."""
    directory = bundles_dir(settings)
    result: Dict[str, Dict[str, Any]] = {}
    if not directory.exists():
        return result
    for path in sorted(directory.glob(f"*{MANIFEST_SUFFIX}")):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        experiment_id = manifest.get("experiment_id") or path.name.removesuffix(
            MANIFEST_SUFFIX
        )
        if bundle_path(settings, str(experiment_id)).exists():
            result[str(experiment_id)] = manifest
    return result


def latest_bundle_experiment(settings: TrendSettings) -> Optional[str]:
    manifests = list_bundles(settings)
    if not manifests:
        return None
    return max(
        manifests,
        key=lambda key: (
            str(manifests[key].get("saved_at") or ""),
            str(manifests[key].get("data_end") or ""),
        ),
    )
