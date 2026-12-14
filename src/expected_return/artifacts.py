"""Experiment artefacts for expected-return walk-forwards.

An experiment directory is self-describing: the config, the fit reports, the
evaluation tables and the per-origin predictions are written next to each other
so a later audit can reconstruct exactly what happened.  Nothing here mutates
the durable ledger; that is handled by :mod:`src.expected_return.ledger`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .config import ExpectedReturnSettings


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_experiment_id(prefix: str = "exp_ret") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}"


def experiment_dir(settings: ExpectedReturnSettings, experiment_id: str) -> Path:
    return settings.experiments_dir() / str(experiment_id)


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    if frame is None or frame.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def _write_json(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def write_experiment(
    settings: ExpectedReturnSettings,
    experiment_id: str,
    *,
    predictions: pd.DataFrame,
    outcomes: pd.DataFrame,
    joined: pd.DataFrame,
    metrics: pd.DataFrame,
    comparison: pd.DataFrame,
    evaluation: Optional[Dict[str, Any]] = None,
    feature_importance: Optional[pd.DataFrame] = None,
    fit_reports: Optional[pd.DataFrame] = None,
    feature_columns: Optional[List[str]] = None,
    manifest: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write one experiment directory and return its path."""
    directory = experiment_dir(settings, experiment_id)
    directory.mkdir(parents=True, exist_ok=True)
    _write_frame(predictions, directory / "predictions.parquet")
    _write_frame(outcomes, directory / "outcomes.parquet")
    _write_frame(joined, directory / "joined.parquet")
    _write_frame(metrics, directory / "metrics.parquet")
    _write_frame(comparison, directory / "comparison.parquet")
    if feature_importance is not None:
        _write_frame(feature_importance, directory / "feature_importance.parquet")
    if fit_reports is not None:
        _write_frame(fit_reports, directory / "fit_reports.parquet")
    if evaluation:
        for name, frame in evaluation.items():
            if isinstance(frame, pd.DataFrame):
                _write_frame(frame, directory / f"{name}.parquet")
    payload = dict(manifest or {})
    payload.setdefault("experiment_id", experiment_id)
    payload.setdefault("created_at", _utc_now())
    payload.setdefault("settings", settings.to_dict())
    if feature_columns is not None:
        payload["feature_columns"] = list(feature_columns)
    _write_json(payload, directory / "manifest.json")
    return directory


def list_experiments(settings: ExpectedReturnSettings) -> pd.DataFrame:
    root = settings.experiments_dir()
    if not root.exists():
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        manifest_path = directory / "manifest.json"
        payload: Dict[str, Any] = {}
        if manifest_path.exists():
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = {}
        rows.append(
            {
                "experiment_id": directory.name,
                "created_at": payload.get("created_at"),
                "horizons": payload.get("horizons"),
                "n_predictions": payload.get("n_predictions"),
                "n_outcomes": payload.get("n_outcomes"),
                "models": payload.get("models"),
                "path": str(directory),
            }
        )
    return pd.DataFrame(rows)


def load_experiment(
    settings: ExpectedReturnSettings, experiment_id: str
) -> Dict[str, Any]:
    directory = experiment_dir(settings, experiment_id)
    if not directory.exists():
        raise FileNotFoundError(f"experiment {experiment_id!r} not found at {directory}")
    payload: Dict[str, Any] = {"directory": str(directory)}
    for file in directory.glob("*.parquet"):
        try:
            payload[file.stem] = pd.read_parquet(file)
        except Exception:  # pragma: no cover - unreadable artefact
            payload[file.stem] = pd.DataFrame()
    manifest = directory / "manifest.json"
    if manifest.exists():
        payload["manifest"] = json.loads(manifest.read_text(encoding="utf-8"))
    return payload


def latest_experiment(settings: ExpectedReturnSettings) -> Optional[str]:
    experiments = list_experiments(settings)
    if experiments.empty:
        return None
    if "created_at" in experiments.columns:
        experiments = experiments.sort_values("created_at", na_position="first")
    return str(experiments.iloc[-1]["experiment_id"])


def experiment_summary(directory: Path) -> Dict[str, Any]:
    directory = Path(directory)
    summary: Dict[str, Any] = {"path": str(directory), "exists": directory.exists()}
    if not directory.exists():
        return summary
    for file in sorted(directory.glob("*.parquet")):
        try:
            frame = pd.read_parquet(file)
            summary[file.stem] = int(len(frame))
        except Exception:  # pragma: no cover - unreadable artefact
            summary[file.stem] = None
    manifest = directory / "manifest.json"
    if manifest.exists():
        summary["manifest"] = json.loads(manifest.read_text(encoding="utf-8"))
    return summary
