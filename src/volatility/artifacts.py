"""Experiment artefacts for volatility forecasts.

Layout::

    outputs/volatility_forecast/
        ledger.parquet              # shared, append-only forecast ledger
        evaluations.parquet         # shared, append-only matured outcomes
        ledger.meta.json
        experiments/<experiment_id>/
            metadata.json
            config_snapshot.yaml
            forecasts.csv
            evaluations.csv
            metrics.csv
            comparisons.csv
            ranking.csv
            by_regime.csv
            by_volatility_level.csv
            by_period.csv
            calibration.csv
            failures.csv
            fit_reports.json
            ledger_reference.json

Nothing is overwritten unless the caller passes ``overwrite=True`` *and* names the
experiment.  The shared ledger is never rewritten by this module; that is the
ledger's own append-only job.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from ..config import Config
from .config import VolatilitySettings
from .walk_forward import VolatilityResult


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return str(value)
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    return value


def _write_csv(frame: pd.DataFrame, path: Path) -> int:
    if frame is None or frame.empty:
        frame = pd.DataFrame()
    export = frame.copy()
    for column in export.columns:
        if pd.api.types.is_datetime64_any_dtype(export[column]):
            export[column] = export[column].astype(str)
    export.to_csv(path, index=False)
    return int(len(export))


def write_experiment(
    result: VolatilityResult,
    settings: VolatilitySettings,
    cfg: Optional[Config] = None,
    *,
    overwrite: bool = False,
) -> Path:
    """Write one experiment directory and return its path."""
    experiment_id = str(result.metadata.get("experiment_id") or "unknown")
    target = settings.experiments_dir() / experiment_id
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"{target} already exists. Pass overwrite=True (the UI exposes this as an "
            "explicit checkbox) to replace this experiment's files. The shared ledger is "
            "append-only and is not touched by this flag."
        )
    target.mkdir(parents=True, exist_ok=True)

    files: Dict[str, int] = {}
    files["forecasts.csv"] = _write_csv(result.forecasts, target / "forecasts.csv")
    files["evaluations.csv"] = _write_csv(result.evaluations, target / "evaluations.csv")
    files["metrics.csv"] = _write_csv(result.metrics, target / "metrics.csv")
    files["comparisons.csv"] = _write_csv(result.comparisons, target / "comparisons.csv")
    files["ranking.csv"] = _write_csv(result.ranking, target / "ranking.csv")
    files["by_regime.csv"] = _write_csv(result.by_regime, target / "by_regime.csv")
    files["by_volatility_level.csv"] = _write_csv(
        result.by_volatility_level, target / "by_volatility_level.csv"
    )
    files["by_period.csv"] = _write_csv(result.by_period, target / "by_period.csv")
    files["calibration.csv"] = _write_csv(result.calibration, target / "calibration.csv")
    files["failures.csv"] = _write_csv(result.failures, target / "failures.csv")

    meta = {**result.metadata, "files": files, "calibration_summary": result.calibration_summary}
    (target / "metadata.json").write_text(
        json.dumps(_json_safe(meta), indent=2, default=str),
        encoding="utf-8",
    )
    (target / "fit_reports.json").write_text(
        json.dumps(_json_safe(result.metadata.get("fit_reports", [])), indent=2, default=str),
        encoding="utf-8",
    )
    with (target / "config_snapshot.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(_json_safe(settings.to_dict()), handle, sort_keys=True)
    (target / "ledger_reference.json").write_text(
        json.dumps(
            {
                "ledger": str(settings.ledger_path()),
                "evaluations": str(settings.evaluations_path()),
                "experiment_id": experiment_id,
                "forecast_id_prefix": None,
                "note": (
                    "The shared ledger is append-only. This experiment's rows are identified "
                    "by experiment_id; later runs with a new model version never replace them."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return target


def list_experiments(settings: VolatilitySettings) -> List[Dict[str, Any]]:
    root = settings.experiments_dir()
    if not root.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for path in sorted(root.iterdir(), reverse=True):
        if not path.is_dir():
            continue
        meta_path = path / "metadata.json"
        meta: Dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        rows.append(
            {
                "experiment_id": path.name,
                "path": str(path),
                "generated_at": meta.get("generated_at"),
                "n_forecasts": meta.get("n_forecasts"),
                "n_evaluations": meta.get("n_evaluations"),
                "n_failures": meta.get("n_failures"),
                "models": meta.get("models"),
                "data_start": meta.get("data_start"),
                "data_end": meta.get("data_end"),
            }
        )
    return rows
