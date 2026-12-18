"""Read-only snapshot API for sentiment intelligence page."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import pandas as pd

from .config import SentimentIntelligenceSettings, settings_from_config
from .ledger import FORECAST_COLS, OUTCOME_COLS, load_table
from .storage import read_json


@dataclass
class SentimentSnapshot:
    n_forecasts: int
    n_matured_outcomes: int
    latest_forecast_at: Optional[str]
    source_status: Dict[str, Any]
    coverage: Dict[str, Any]
    note: str = ""


def latest_sentiment_snapshot(cfg=None) -> SentimentSnapshot:
    if isinstance(cfg, SentimentIntelligenceSettings):
        settings = cfg
    else:
        settings = settings_from_config(cfg) if cfg is not None else settings_from_config()
    forecasts = load_table(settings.ledger_path(), FORECAST_COLS)
    outcomes = load_table(settings.outcomes_path(), OUTCOME_COLS)
    coverage = read_json(settings.coverage_path(), default={}) or {}
    if forecasts.empty:
        note = "No sentiment forecasts yet. Collect real data, accumulate history, then run walk-forward."
    else:
        note = ""
    latest = None
    if not forecasts.empty and "timestamp" in forecasts.columns:
        ts = pd.to_datetime(forecasts["timestamp"], utc=True, errors="coerce").dropna()
        if not ts.empty:
            latest = ts.max().isoformat()
    n_matured = int(pd.to_numeric(outcomes.get("matured", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()) if not outcomes.empty else 0
    return SentimentSnapshot(
        n_forecasts=int(len(forecasts)),
        n_matured_outcomes=n_matured,
        latest_forecast_at=latest,
        source_status=coverage.get("source_status", {}) if isinstance(coverage, dict) else {},
        coverage=coverage.get("datasets", {}) if isinstance(coverage, dict) else {},
        note=note,
    )
