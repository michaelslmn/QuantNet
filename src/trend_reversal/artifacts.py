"""Read-only experiment artifacts for Trend Reversal Intelligence."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import pandas as pd

from .config import TrendReversalSettings


def new_experiment_id(prefix: str = "trev") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}"


def experiment_dir(settings: TrendReversalSettings, experiment_id: str) -> Path:
    return settings.experiments_dir() / str(experiment_id)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(suffix=".json.tmp", dir=str(path.parent))
    os.close(handle)
    tmp_path = Path(tmp)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:  # pragma: no cover - Windows lock
                pass


def write_experiment(
    settings: TrendReversalSettings,
    experiment_id: str,
    *,
    predictions: pd.DataFrame,
    outcomes: pd.DataFrame,
    tables: Mapping[str, pd.DataFrame],
    metadata: Mapping[str, Any],
    overwrite: bool = False,
) -> Path:
    target = experiment_dir(settings, experiment_id)
    if target.exists() and not overwrite:
        raise FileExistsError(f"experiment {experiment_id} already exists at {target}")
    target.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(target / "predictions.csv", index=False)
    outcomes.to_csv(target / "outcomes.csv", index=False)
    for name, frame in tables.items():
        safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in str(name))
        frame.to_csv(target / f"{safe}.csv", index=False)
    meta = {
        "experiment_id": str(experiment_id),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_hash": settings.config_hash(),
        "symbol": settings.symbol,
        "timeframe": settings.timeframe,
        "horizons": settings.horizon_bars,
        **{k: v for k, v in metadata.items() if k not in {"experiment_id", "created_at"}},
    }
    _atomic_write(target / "metadata.json", json.dumps(meta, indent=2, default=str))
    _atomic_write(
        target / "config_snapshot.json",
        json.dumps(settings.to_dict(), indent=2, default=str),
    )
    return target


def list_experiments(settings: TrendReversalSettings) -> pd.DataFrame:
    root = settings.experiments_dir()
    if not root.exists():
        return pd.DataFrame(columns=["experiment_id", "created_at", "path"])
    rows = []
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        meta_path = path / "metadata.json"
        created = ""
        if meta_path.exists():
            try:
                created = str(json.loads(meta_path.read_text(encoding="utf-8")).get("created_at", ""))
            except Exception:  # pragma: no cover - corrupt artifact
                created = ""
        rows.append(
            {"experiment_id": path.name, "created_at": created, "path": str(path)}
        )
    frame = pd.DataFrame(rows)
    return frame.sort_values("created_at", ascending=False).reset_index(drop=True) if not frame.empty else frame


def load_experiment(settings: TrendReversalSettings, experiment_id: str) -> Dict[str, Any]:
    target = experiment_dir(settings, experiment_id)
    if not target.exists():
        raise FileNotFoundError(f"unknown experiment {experiment_id}")
    out: Dict[str, Any] = {}
    for path in target.iterdir():
        if path.suffix == ".json":
            out[path.stem] = json.loads(path.read_text(encoding="utf-8"))
        elif path.suffix == ".csv":
            out[path.stem] = pd.read_csv(path)
    return out


def latest_experiment(settings: TrendReversalSettings) -> Optional[str]:
    frame = list_experiments(settings)
    return str(frame.iloc[0]["experiment_id"]) if not frame.empty else None


__all__ = [
    "experiment_dir",
    "latest_experiment",
    "list_experiments",
    "load_experiment",
    "new_experiment_id",
    "write_experiment",
]
