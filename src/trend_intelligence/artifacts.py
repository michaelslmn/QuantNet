"""Experiment artefacts for trend intelligence.

Layout::

    outputs/trend_intelligence/
        predictions.parquet       # shared, append-only
        outcomes.parquet          # shared, append-only, separate from predictions
        predictions.meta.json
        experiments/<experiment_id>/
            metadata.json
            config_snapshot.json
            predictions.csv
            outcomes.csv
            metrics.csv
            ranking.csv
            by_period.csv
            calibration.csv
            per_class.csv
            confusion_*.csv
            comparisons.csv
            diagnostics.csv
            cost_sensitivity.csv
            fit_reports.json
            indicator_docs.md
            target_docs.csv

The shared ledger is written only through :mod:`src.trend_intelligence.ledger`.
This module writes the per-experiment copies: they are the human-readable record
of one run and are never used to generate a new forecast.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from .config import TrendSettings


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_experiment_id(prefix: str = "trend") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}"


def experiment_dir(settings: TrendSettings, experiment_id: str) -> Path:
    return settings.experiments_dir() / str(experiment_id)


def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def write_experiment(
    settings: TrendSettings,
    experiment_id: str,
    *,
    predictions: pd.DataFrame,
    outcomes: pd.DataFrame,
    tables: Mapping[str, pd.DataFrame],
    metadata: Mapping[str, Any],
    fit_reports: Optional[Mapping[str, Any]] = None,
    indicator_docs: Optional[str] = None,
    target_docs: Optional[pd.DataFrame] = None,
    overwrite: bool = False,
) -> Path:
    """Write one experiment directory and return its path."""
    directory = experiment_dir(settings, experiment_id)
    if directory.exists() and not overwrite:
        raise FileExistsError(
            f"experiment {experiment_id!r} already exists at {directory}; "
            "choose a new id or pass overwrite=True"
        )
    directory.mkdir(parents=True, exist_ok=True)

    payload = dict(metadata)
    payload.setdefault("experiment_id", experiment_id)
    payload.setdefault("created_at", _utc_now())
    payload.setdefault("config_hash", settings.config_hash())
    payload.setdefault("symbol", settings.symbol)
    payload.setdefault("timeframe", settings.timeframe)
    payload.setdefault("horizons", settings.horizon_bars)
    (directory / "metadata.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    (directory / "config_snapshot.json").write_text(
        json.dumps(settings.to_dict(), indent=2, default=str), encoding="utf-8"
    )
    if fit_reports is not None:
        (directory / "fit_reports.json").write_text(
            json.dumps(fit_reports, indent=2, default=str), encoding="utf-8"
        )
    if indicator_docs is not None:
        (directory / "indicator_docs.md").write_text(indicator_docs, encoding="utf-8")
    if target_docs is not None:
        _write_frame(target_docs, directory / "target_docs.csv")

    _write_frame(predictions, directory / "predictions.csv")
    _write_frame(outcomes, directory / "outcomes.csv")
    for name, frame in tables.items():
        if frame is None:
            continue
        _write_frame(frame, directory / f"{name}.csv")
    return directory


def list_experiments(settings: TrendSettings) -> pd.DataFrame:
    root = settings.experiments_dir()
    rows: List[Dict[str, Any]] = []
    if not root.exists():
        return pd.DataFrame(columns=["experiment_id", "created_at", "rows", "path"])
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        meta_path = child / "metadata.json"
        meta: Dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {"note": "metadata unreadable"}
        rows.append(
            {
                "experiment_id": meta.get("experiment_id", child.name),
                "created_at": meta.get("created_at"),
                "n_predictions": meta.get("n_predictions"),
                "n_matured": meta.get("n_matured"),
                "models": ", ".join(meta.get("models", [])) if isinstance(meta.get("models"), list) else meta.get("models"),
                "path": str(child),
            }
        )
    return pd.DataFrame(rows).sort_values("created_at", ascending=False, na_position="last") if rows else pd.DataFrame(columns=["experiment_id", "created_at", "n_predictions", "n_matured", "models", "path"])


def load_experiment(settings: TrendSettings, experiment_id: str) -> Dict[str, Any]:
    directory = experiment_dir(settings, experiment_id)
    if not directory.exists():
        raise FileNotFoundError(f"no experiment {experiment_id!r} at {directory}")
    result: Dict[str, Any] = {"directory": str(directory)}
    for path in directory.glob("*.json"):
        try:
            result[path.stem] = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            result[path.stem] = None
    for path in directory.glob("*.csv"):
        try:
            result[path.stem] = pd.read_csv(path)
        except Exception:  # noqa: BLE001 - a corrupt artefact should not hide the rest
            result[path.stem] = None
    docs = directory / "indicator_docs.md"
    if docs.exists():
        result["indicator_docs"] = docs.read_text(encoding="utf-8")
    return result


def latest_experiment(settings: TrendSettings) -> Optional[str]:
    table = list_experiments(settings)
    if table.empty:
        return None
    return str(table.iloc[0]["experiment_id"])


def experiment_summary(directory: Path) -> Dict[str, Any]:
    directory = Path(directory)
    meta_path = directory / "metadata.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
