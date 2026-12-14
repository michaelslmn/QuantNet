"""Calibrated expected high-low price range forecasts.

The package estimates a causal prediction interval for the **entire future
high-low trading range**, not merely for a future close.  Forecasts and outcomes
are stored in separate append-only ledgers, and every interval is scored
out-of-sample with joint conformal calibration.
"""

from .config import ExpectedRangeSettings, settings_from_config
from .walk_forward import forecast_latest, run_walk_forward

__all__ = [
    "ExpectedRangeSettings",
    "forecast_latest",
    "run_walk_forward",
    "settings_from_config",
]
