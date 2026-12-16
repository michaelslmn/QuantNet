"""Experiment artifact writer for market-structure intelligence."""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from .config import MarketStructureSettings
from .walk_forward import MSResult


def new_experiment_id(prefix: str = 'ms') -> str:
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def write_experiment(result: MSResult, experiment_id: str | None = None) -> Path:
    settings = result.settings
    exp_id = experiment_id or new_experiment_id()
    root = settings.experiments_dir() / exp_id
    root.mkdir(parents=True, exist_ok=False)
    meta = {
        'experiment_id': exp_id,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'config_hash': settings.config_hash(),
        'settings': settings.to_dict(),
        'n_forecasts': int(len(result.forecasts)),
        'n_outcomes': int(len(result.outcomes)),
        'n_failures': len(result.failures),
    }
    (root / 'metadata.json').write_text(json.dumps(meta, indent=2, default=str), encoding='utf-8')
    result.forecasts.to_csv(root / 'forecasts.csv', index=False)
    result.outcomes.to_csv(root / 'outcomes.csv', index=False)
    result.joined.to_csv(root / 'joined.csv', index=False)
    result.metrics.to_csv(root / 'metrics.csv', index=False)
    (root / 'failures.json').write_text(json.dumps(result.failures, indent=2, default=str), encoding='utf-8')
    return root
