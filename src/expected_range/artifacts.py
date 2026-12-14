"""Experiment artifact writer for expected high-low ranges."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from .config import ExpectedRangeSettings


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_experiment_id(prefix: str = "erange") -> str:
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def write_experiment(
    settings: ExpectedRangeSettings,
    experiment_id: str,
    *,
    predictions: pd.DataFrame,
    outcomes: pd.DataFrame,
    joined: pd.DataFrame,
    validation: Dict[str, Any],
    manifest: Dict[str, Any],
) -> Path:
    """Write one self-describing experiment directory. Never overwrite."""
    target = settings.experiments_dir() / experiment_id
    if target.exists():
        raise FileExistsError(f"experiment directory already exists: {target}")
    target.mkdir(parents=True)
    tables = {
        "predictions.csv": predictions,
        "outcomes.csv": outcomes,
        "joined.csv": joined,
        "validation_summary.csv": pd.DataFrame([validation["summary"]]),
        "coverage_by_regime.csv": validation["by_regime"],
        "coverage_by_vol_regime.csv": validation["by_vol_regime"],
        "coverage_by_horizon.csv": validation["by_horizon"],
        "candidate_comparison.csv": validation["by_method"],
    }
    for name, frame in tables.items():
        if frame is None or frame.empty:
            pd.DataFrame().to_csv(target / name, index=False)
        else:
            frame.to_csv(target / name, index=False)
    (target / "config_snapshot.yaml").write_text(
        json.dumps(settings.to_dict(), indent=2, default=str), encoding="utf-8"
    )
    full_manifest = {
        **manifest,
        "created_at": manifest.get("created_at") or _utc_now(),
        "experiment_id": experiment_id,
        "config_hash": settings.config_hash(),
        "research_only": True,
    }
    (target / "metadata.json").write_text(
        json.dumps(full_manifest, indent=2, default=str), encoding="utf-8"
    )
    return target
