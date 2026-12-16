"""Market Structure & Price Action Intelligence.

Causal, walk-forward, ledger-backed research module for BTCUSDT 15m.
All live features use information available at the forecast timestamp.
Training labels use future windows only after outcomes mature.
"""

from .config import MarketStructureSettings, settings_from_config
from .api import latest_market_structure_snapshot

__all__ = [
    "MarketStructureSettings",
    "settings_from_config",
    "latest_market_structure_snapshot",
]
