"""Read-only API for liquidity intelligence page."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import pandas as pd

from .config import settings_from_config
from .ledger import FORECAST_COLS, OUTCOME_COLS, load_table
from .storage import read_json


@dataclass
class LiquiditySnapshot:
    as_of: Optional[str]
    origin_timestamp: Optional[str]
    liquidity_score: Optional[float]
    liquidity_regime: Optional[str]
    n_forecasts: int
    n_matured_outcomes: int
    data_available: bool
    stale: bool
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def latest_liquidity_snapshot(cfg=None) -> LiquiditySnapshot:
    settings = settings_from_config(cfg) if cfg is not None else settings_from_config()
    forecasts = load_table(settings.ledger_path(), FORECAST_COLS)
    outcomes = load_table(settings.outcomes_path(), OUTCOME_COLS)
    coverage = read_json(settings.coverage_path(), default={}) or {}
    datasets = (coverage.get("datasets") or {}) if isinstance(coverage, dict) else {}
    derived_cov = datasets.get("derived_microstructure_features", {}) if isinstance(datasets, dict) else {}
    has_data = bool(derived_cov.get("rows", 0))
    if forecasts.empty:
        note = "No liquidity forecasts yet."
        if not has_data:
            note = "No real liquidity data collected yet. Start the collector to gather Binance USD-M order-book/trade data."
        return LiquiditySnapshot(None, None, None, None, 0, int(len(outcomes)), has_data, True, note)
    ts = pd.to_datetime(forecasts["timestamp"], utc=True, errors="coerce")
    latest = ts.max()
    latest_rows = forecasts.loc[ts == latest]
    score = None
    regime = None
    if "liquidity_score" in latest_rows.columns:
        s = pd.to_numeric(latest_rows["liquidity_score"], errors="coerce")
        if s.notna().any():
            score = float(s.dropna().iloc[-1])
    if "liquidity_regime" in latest_rows.columns:
        vals = latest_rows["liquidity_regime"].dropna().astype(str)
        if not vals.empty:
            regime = str(vals.iloc[-1])
    return LiquiditySnapshot(
        as_of=latest.isoformat() if pd.notna(latest) else None,
        origin_timestamp=latest.isoformat() if pd.notna(latest) else None,
        liquidity_score=score,
        liquidity_regime=regime,
        n_forecasts=int(len(forecasts)),
        n_matured_outcomes=int(outcomes["actual_value"].notna().sum()) if not outcomes.empty and "actual_value" in outcomes.columns else int(len(outcomes)),
        data_available=has_data,
        stale=False,
        note="",
    )
