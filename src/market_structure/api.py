"""Read-only API for latest market-structure forecasts."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import pandas as pd

from .config import settings_from_config
from .ledger import load_table, FORECAST_COLS, OUTCOME_COLS


@dataclass
class MarketStructureSnapshot:
    as_of: Optional[str]
    origin_timestamp: Optional[str]
    structure_state: Optional[str]
    n_forecasts: int
    n_matured_outcomes: int
    stale: bool
    note: str = ''

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def latest_market_structure_snapshot(cfg=None) -> MarketStructureSnapshot:
    settings = settings_from_config(cfg) if cfg is not None else settings_from_config()
    forecasts = load_table(settings.ledger_path(), FORECAST_COLS)
    outcomes = load_table(settings.outcomes_path(), OUTCOME_COLS)
    if forecasts.empty:
        return MarketStructureSnapshot(None, None, None, 0, 0, True, 'No market-structure forecasts in ledger.')
    ts = pd.to_datetime(forecasts['timestamp'], utc=True, errors='coerce')
    latest = ts.max()
    latest_rows = forecasts.loc[ts == latest]
    structure = None
    if 'structure_state' in latest_rows.columns and not latest_rows['structure_state'].dropna().empty:
        structure = str(latest_rows['structure_state'].dropna().iloc[-1])
    stale = False
    note = ''
    if pd.notna(latest):
        age = pd.Timestamp.utcnow() - latest.tz_convert('UTC')
        stale = age > pd.Timedelta(hours=24)
        note = f'Latest origin age: {age}.'
    return MarketStructureSnapshot(
        as_of=pd.Timestamp.utcnow().isoformat(),
        origin_timestamp=latest.isoformat() if pd.notna(latest) else None,
        structure_state=structure,
        n_forecasts=int(len(forecasts)),
        n_matured_outcomes=int(len(outcomes)),
        stale=stale,
        note=note,
    )
