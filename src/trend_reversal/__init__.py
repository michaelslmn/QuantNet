"""Trend Reversal Intelligence.

Read-only, confirmation-only reversal probabilities integrated into the existing
Trend Intelligence page.  Nothing in this package places trades or changes an
existing signal, forecast or risk setting.

The public surface used by the app and the CLI is :mod:`src.trend_reversal.api`.
"""

from .api import TrendReversalAPI, api_documentation, get_trend_reversal
from .config import (
    DIRECTION_TRANSITIONS,
    MODEL_LABELS,
    OUTCOME_CLASSES,
    RISK_CLASSES,
    TREND_CLASSES,
    Horizon,
    TrendReversalConfigError,
    TrendReversalSettings,
    horizon_catalog,
    model_label,
    settings_are_enabled,
    settings_from_config,
)
from .walk_forward import ReversalRunResult, TrendReversalRunError, run_walk_forward

__all__ = [
    "TrendReversalAPI",
    "ReversalRunResult",
    "TrendReversalRunError",
    "api_documentation",
    "get_trend_reversal",
    "run_walk_forward",
    "DIRECTION_TRANSITIONS",
    "MODEL_LABELS",
    "OUTCOME_CLASSES",
    "RISK_CLASSES",
    "TREND_CLASSES",
    "Horizon",
    "TrendReversalConfigError",
    "TrendReversalSettings",
    "horizon_catalog",
    "model_label",
    "settings_are_enabled",
    "settings_from_config",
]
